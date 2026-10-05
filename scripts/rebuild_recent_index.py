#!/usr/bin/env python
"""Keep idx_segments_tsv_recent -- a GIN index over only the segments search can
return -- covering the search window. Run nightly, after midnight moves the
window (cron 00:20).

Search shows the last HSEARCH_SEARCH_DAYS broadcast days (hsearch_app), while
the database keeps everything; the full tsv index made every search read the
whole archive and drop what was older (modi 3.0 s, stock market 7.0 s for the
match step, against 1.0 / 1.5 s through this index). The index is partial,
"WHERE id >= N", N being the lowest segment id of any slot inside the window,
and is commented "from YYYYMMDD" -- hsearch_app reads both and adds s.id >= N
to every search only while the index covers the whole window. So a rebuild
that fails leaves search complete, just slower.

  python scripts/rebuild_recent_index.py

The new index is built beside the old (CONCURRENTLY, ingest keeps writing),
then swapped in by rename. Over the unix socket like pg_backup.sh.
"""
import datetime
import os
import re
import time

import psycopg2

DAYS = int(os.environ.get("HSEARCH_SEARCH_DAYS", "14"))
DSN = os.environ.get("PG_DSN") or (
    f"host={os.path.expanduser('~/pg_hindi_test')} port=5433 dbname=transcriptions")
NAME = "idx_segments_tsv_recent"


def log(msg):
    print(f"{time.strftime('%Y-%m-%d %H:%M:%S')} {msg}", flush=True)


def main():
    day = (datetime.date.today() - datetime.timedelta(days=DAYS - 1)).strftime("%Y%m%d")
    con = psycopg2.connect(DSN)
    con.autocommit = True                  # CONCURRENTLY cannot run inside a transaction
    cur = con.cursor()
    cur.execute("SELECT min(s.id) FROM segments s WHERE s.slot_id IN (SELECT id FROM slots WHERE date >= %s)", (day,))
    n = cur.fetchone()[0]
    if n is None:
        log(f"no segments from {day} on; index left as it is")
        return
    cur.execute("SELECT pg_get_expr(i.indpred, i.indrelid) FROM pg_index i JOIN pg_class c ON c.oid = i.indexrelid "
                "WHERE c.relname = %s AND i.indisvalid", (NAME,))
    row = cur.fetchone()
    have = re.search(r"id >= (\d+)", row[0]) if row else None
    if have and int(have.group(1)) == n:
        cur.execute(f"COMMENT ON INDEX {NAME} IS %s", (f"from {day}",))
        log(f"{NAME} already starts at id {n}; marked from {day}")
        return
    t = time.time()
    cur.execute(f"DROP INDEX CONCURRENTLY IF EXISTS {NAME}_new")        # a half-built one from a failed run
    cur.execute(f"CREATE INDEX CONCURRENTLY {NAME}_new ON segments USING gin (tsv) WHERE id >= {int(n)}")
    cur.execute(f"COMMENT ON INDEX {NAME}_new IS %s", (f"from {day}",))
    cur.execute(f"DROP INDEX CONCURRENTLY IF EXISTS {NAME}")
    cur.execute(f"ALTER INDEX {NAME}_new RENAME TO {NAME}")
    cur.execute("SELECT pg_size_pretty(pg_relation_size(%s))", (NAME,))
    log(f"{NAME} rebuilt from {day} (id >= {n}) in {time.time() - t:.0f}s, {cur.fetchone()[0]}")


if __name__ == "__main__":
    main()
