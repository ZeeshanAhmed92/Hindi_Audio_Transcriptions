#!/usr/bin/env python
"""Keep only the last PG_KEEP_DAYS broadcast days in Postgres (default 14).

  python scripts/pg_retention.py            show what would be deleted (changes nothing)
  python scripts/pg_retention.py --apply    delete it

Today is one of the days kept: on 27 Sep with 14 days the archive keeps
14..27 Sep and deletes 13 Sep and older; on 28 Sep 14 Sep goes, on 29 Sep
15 Sep, and so on (user, 2026-09-27).

A day is slots.date, the broadcast date. Deleting a slot cascades to its
segments, and from them to alerts, name_findings, segment_corrections and
job_slots (ON DELETE CASCADE, every one of them indexed). alerts_removed has
no foreign key and is pruned by air_time. One transaction per date, so ingest
never waits behind one long delete and an interrupted run leaves whole days.

Then the word lists search reads: segments_vocab is a matview over ts_stat of
the whole corpus, so refreshing it drops the words only deleted days used;
search_vocab's sync only ever adds, so it loses what segments_vocab no longer
has here.

Not touched: keywords, word bank, channel config, saved searches, caches,
queue_jobs rows (their job_slots for deleted days go with the slots), and the
old upload-a-file jobs (jobs / transcriptions).

Over the unix socket like pg_backup.sh, which pg_hba trusts, so cron needs no
password.
"""
import argparse
import datetime
import os
import sys
import time

import psycopg2

KEEP_DAYS = int(os.environ.get("PG_KEEP_DAYS", "14"))
DSN = os.environ.get("PG_DSN") or (
    f"host={os.path.expanduser('~/pg_hindi_test')} port=5433 dbname=transcriptions")


def log(msg):
    print(f"{time.strftime('%Y-%m-%d %H:%M:%S')} {msg}", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--apply", action="store_true", help="delete (default: only report)")
    ap.add_argument("--days", type=int, default=KEEP_DAYS, help="days to keep, today included")
    a = ap.parse_args()
    if a.days < 1:
        sys.exit("--days must be at least 1")
    first_kept = datetime.date.today() - datetime.timedelta(days=a.days - 1)
    cutoff = first_kept.strftime("%Y%m%d")

    con = psycopg2.connect(DSN)
    cur = con.cursor()
    cur.execute("""SELECT sl.date, count(DISTINCT sl.id), count(seg.id)
                   FROM slots sl LEFT JOIN segments seg ON seg.slot_id = sl.id
                   WHERE sl.date < %s GROUP BY 1 ORDER BY 1""", (cutoff,))
    days = cur.fetchall()
    cur.execute("SELECT count(*) FROM alerts_removed WHERE air_time < %s", (first_kept.isoformat(),))
    removed_log = cur.fetchone()[0]
    mode = "deleting" if a.apply else "DRY RUN, would delete"
    log(f"keep {a.days} days = {first_kept:%d %b %Y} onward; {mode}: {len(days)} dates, "
        f"{sum(d[1] for d in days):,} slots, {sum(d[2] for d in days):,} segments, "
        f"{removed_log:,} alerts_removed rows")
    if not a.apply:
        for d, n_slots, n_segs in days:
            log(f"  {d}  {n_slots:>5} slots  {n_segs:>9,} segments")
        cur.execute("""SELECT (SELECT count(*) FROM alerts al JOIN segments s ON s.id = al.segment_id
                               JOIN slots sl ON sl.id = s.slot_id WHERE sl.date < %s),
                              (SELECT count(*) FROM name_findings n JOIN segments s ON s.id = n.segment_id
                               JOIN slots sl ON sl.id = s.slot_id WHERE sl.date < %s)""", (cutoff, cutoff))
        n_alerts, n_findings = cur.fetchone()
        log(f"  with them: {n_alerts:,} alerts, {n_findings:,} name_findings")
        return

    for d, n_slots, n_segs in days:
        t = time.time()
        cur.execute("DELETE FROM slots WHERE date = %s", (d,))
        con.commit()
        log(f"  {d}: {cur.rowcount} slots, {n_segs:,} segments deleted in {time.time() - t:.0f}s")
    if removed_log:
        cur.execute("DELETE FROM alerts_removed WHERE air_time < %s", (first_kept.isoformat(),))
        con.commit()
    if not days:
        return

    # The same three steps as db.refresh_vocab: watermark read BEFORE the refresh.
    t = time.time()
    cur.execute("SELECT COALESCE(MAX(id), 0) FROM segments")
    high = cur.fetchone()[0]
    con.commit()
    cur.execute("REFRESH MATERIALIZED VIEW CONCURRENTLY segments_vocab")
    cur.execute("UPDATE vocab_state SET max_segment_id = %s, refreshed_at = %s",
                (high, time.strftime("%Y-%m-%d %H:%M:%S")))
    con.commit()
    cur.execute("DELETE FROM search_vocab v WHERE NOT EXISTS "
                "(SELECT 1 FROM segments_vocab sv WHERE sv.term = v.term)")
    gone = cur.rowcount
    con.commit()
    log(f"word lists: segments_vocab refreshed, {gone:,} words dropped from search_vocab "
        f"in {time.time() - t:.0f}s")


if __name__ == "__main__":
    main()
