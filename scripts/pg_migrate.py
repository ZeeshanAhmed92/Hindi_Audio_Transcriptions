#!/usr/bin/env python
"""Copy transcriptions.db into the Postgres test cluster.

    python scripts/pg_migrate.py [--truncate] [--only TABLE,TABLE]

READ-ONLY on SQLite. The file is opened through a file: URI with mode=ro, so a
bug in here cannot write to the production database — it would fail instead.

Idempotent by construction: every row goes in with ON CONFLICT DO NOTHING
against the same unique keys the SQLite schema declares, so re-running tops up
what is missing rather than duplicating what is there. --truncate starts clean
instead.

Ordering is not a concern because foreign keys are deferred for the load
(session_replication_role='replica') and orphans are reported afterwards — a
mismatch is worth SEEING rather than crashing halfway through 479k segments.
"""
import argparse
import os
import sqlite3
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import psycopg2                      # noqa: E402
import psycopg2.extras               # noqa: E402

DB_PATH = os.environ.get("TRANSCRIPTION_DB_PATH", "./transcriptions.db")
# Falls back to the UNIX SOCKET, which pg_hba trusts, so a migration can be run
# without the password TCP requires. Sourcing .env overrides this with the real
# DSN and is equally fine.
PG_DSN = os.environ.get(
    "PG_DSN",
    f"host={os.path.expanduser('~/pg_hindi_test')} port=5433 "
    f"dbname=transcriptions user={os.environ.get('USER', 'mediaplanet')}")

# Dependency order is kept for readability even though FKs are deferred.
# `tsv` is GENERATED and must never appear in a column list.
TABLES = [
    "jobs",
    "transcriptions",
    "channel_config",
    "keywords",
    "keyword_variants",
    "slots",
    "queue_jobs",
    "job_slots",
    "segments",
    "segment_corrections",
    "alerts",
    "name_findings",
    "translit_cache",
    "word_bank",
    "llm_review_jobs",
    "llm_reviewed",
]

# Sequences to fast-forward after an explicit-id load, or the next INSERT
# collides with a migrated row.
ID_TABLES = [
    "transcriptions", "keywords", "keyword_variants", "slots", "segments",
    "segment_corrections", "alerts", "name_findings", "translit_cache",
    "word_bank",
]

# Rebuilt in one pass after the load instead of maintained row by row during
# it. On 479k segments this is the difference between minutes and an hour.
DEFERRED_INDEXES = {
    "segments": [("idx_segments_tsv",
                  "CREATE INDEX idx_segments_tsv ON segments USING GIN (tsv)")],
}

BATCH = 5000


def sqlite_con():
    con = sqlite3.connect(f"file:{DB_PATH}?mode=ro", uri=True)
    con.row_factory = sqlite3.Row
    return con


def columns(pg, table):
    """Target columns, in the target's order, minus generated ones."""
    with pg.cursor() as cur:
        cur.execute("""
            SELECT column_name FROM information_schema.columns
             WHERE table_schema='public' AND table_name=%s
               AND is_generated='NEVER'
             ORDER BY ordinal_position""", (table,))
        return [r[0] for r in cur.fetchall()]


def sqlite_columns(lite, table):
    return [r[1] for r in lite.execute(f"PRAGMA table_info({table})")]


def copy_table(lite, pg, table, truncate=False):
    tgt = columns(pg, table)
    src = sqlite_columns(lite, table)
    if not src:
        print(f"  {table:22s} not in sqlite — skipped")
        return 0
    cols = [c for c in tgt if c in src]
    missing = [c for c in tgt if c not in src]
    if missing:
        print(f"  {table:22s} note: {missing} absent in sqlite, left at default")

    with pg.cursor() as cur:
        if truncate:
            cur.execute(f"TRUNCATE {table} CASCADE")
        for name, ddl in DEFERRED_INDEXES.get(table, []):
            cur.execute(f"DROP INDEX IF EXISTS {name}")
    pg.commit()

    collist = ", ".join(f'"{c}"' for c in cols)
    sql = (f"INSERT INTO {table} ({collist}) VALUES %s ON CONFLICT DO NOTHING")
    total = lite.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
    done, t0 = 0, time.time()
    cur_lite = lite.execute(f"SELECT {collist} FROM {table}")

    with pg.cursor() as cur:
        while True:
            rows = cur_lite.fetchmany(BATCH)
            if not rows:
                break
            psycopg2.extras.execute_values(
                cur, sql, [tuple(r) for r in rows], page_size=BATCH)
            done += len(rows)
            if total > 50000:
                pct = 100.0 * done / max(total, 1)
                print(f"\r  {table:22s} {done:>7,}/{total:,} ({pct:5.1f}%)",
                      end="", flush=True)
    pg.commit()

    for name, ddl in DEFERRED_INDEXES.get(table, []):
        print(f"\n  {table:22s} building {name} ...", end="", flush=True)
        with pg.cursor() as cur:
            cur.execute(ddl)
        pg.commit()

    dt = time.time() - t0
    pad = "\n" if total > 50000 else ""
    print(f"{pad}  {table:22s} {done:>7,} rows in {dt:6.1f}s")
    return done


def fix_sequences(pg):
    with pg.cursor() as cur:
        for t in ID_TABLES:
            cur.execute(
                f"SELECT setval(pg_get_serial_sequence('{t}','id'), "
                f"COALESCE((SELECT MAX(id) FROM {t}), 1), "
                f"(SELECT MAX(id) IS NOT NULL FROM {t}))")
    pg.commit()


def check_orphans(pg):
    """FKs were off during the load; say plainly whether that mattered."""
    checks = [
        ("segments.slot_id -> slots",
         "SELECT COUNT(*) FROM segments s LEFT JOIN slots x ON x.id=s.slot_id "
         "WHERE x.id IS NULL"),
        ("alerts.segment_id -> segments",
         "SELECT COUNT(*) FROM alerts a LEFT JOIN segments x ON x.id=a.segment_id "
         "WHERE x.id IS NULL"),
        ("alerts.keyword_id -> keywords",
         "SELECT COUNT(*) FROM alerts a LEFT JOIN keywords x ON x.id=a.keyword_id "
         "WHERE x.id IS NULL"),
        ("name_findings.segment_id -> segments",
         "SELECT COUNT(*) FROM name_findings n LEFT JOIN segments x "
         "ON x.id=n.segment_id WHERE x.id IS NULL"),
        ("llm_reviewed.segment_id -> segments",
         "SELECT COUNT(*) FROM llm_reviewed l LEFT JOIN segments x "
         "ON x.id=l.segment_id WHERE x.id IS NULL"),
        ("transcriptions.job_id -> jobs",
         "SELECT COUNT(*) FROM transcriptions t LEFT JOIN jobs x "
         "ON x.job_id=t.job_id WHERE x.job_id IS NULL"),
        ("job_slots.slot_id -> slots",
         "SELECT COUNT(*) FROM job_slots j LEFT JOIN slots x ON x.id=j.slot_id "
         "WHERE x.id IS NULL"),
    ]
    bad = []
    with pg.cursor() as cur:
        for label, sql in checks:
            cur.execute(sql)
            n = cur.fetchone()[0]
            if n:
                bad.append((label, n))
    if bad:
        print("\nORPHANED ROWS (present in sqlite too — FKs were not enforced "
              "there historically):")
        for label, n in bad:
            print(f"  {n:>7,}  {label}")
    else:
        print("\nreferential integrity: clean")


def verify(lite, pg, tables):
    print("\nrow counts")
    print(f"  {'table':22s} {'sqlite':>9s} {'postgres':>9s}")
    ok = True
    with pg.cursor() as cur:
        for t in tables:
            try:
                a = lite.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0]
            except sqlite3.Error:
                continue
            cur.execute(f"SELECT COUNT(*) FROM {t}")
            b = cur.fetchone()[0]
            flag = "" if a == b else "   <-- MISMATCH"
            ok &= (a == b)
            print(f"  {t:22s} {a:>9,} {b:>9,}{flag}")
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--truncate", action="store_true",
                    help="empty the Postgres tables first")
    ap.add_argument("--only", help="comma-separated subset of tables")
    args = ap.parse_args()

    tables = TABLES
    if args.only:
        want = [t.strip() for t in args.only.split(",")]
        unknown = [t for t in want if t not in TABLES]
        if unknown:
            sys.exit(f"unknown table(s): {', '.join(unknown)}")
        tables = want

    lite = sqlite_con()
    pg = psycopg2.connect(PG_DSN)
    print(f"sqlite   {DB_PATH} (read-only)")
    print(f"postgres {PG_DSN}\n")

    t0 = time.time()
    with pg.cursor() as cur:
        cur.execute("SET session_replication_role = 'replica'")
    try:
        for t in tables:
            copy_table(lite, pg, t, truncate=args.truncate)
        fix_sequences(pg)
    finally:
        with pg.cursor() as cur:
            cur.execute("SET session_replication_role = 'origin'")
        pg.commit()

    print("\nrefreshing segments_vocab (ts_stat over the corpus) ...",
          end="", flush=True)
    t1 = time.time()
    with pg.cursor() as cur:
        cur.execute("REFRESH MATERIALIZED VIEW segments_vocab")
        cur.execute("ANALYZE")
    pg.commit()
    print(f" {time.time()-t1:.1f}s")

    ok = verify(lite, pg, tables)
    check_orphans(pg)
    print(f"\ntotal {time.time()-t0:.1f}s")
    lite.close()
    pg.close()
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
