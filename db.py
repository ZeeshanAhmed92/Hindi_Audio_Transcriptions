"""Shared database helpers.

Postgres is the only backend. The schema lives in pg_schema.sql — including
the legacy `jobs`/`transcriptions` tables that app.init_db() used to create —
so there is one place that describes the database.

SQLite was retired on 2026-08-11 after the corpus was verified copied
row-for-row (498,591 segments, byte-identical text), and the translation layer
that briefly bridged the two went with it: the SQL is now native Postgres, so
what you read in a query is what the server runs.
"""
import contextlib
import os
import re
import threading
from datetime import datetime

import psycopg2
import psycopg2.extras

# Matches scripts/pg_setup.sh: a cluster owned by this unix user on 5433,
# deliberately not the packaged system one on 5432. The real DSN, with the
# password, comes from .env — this default only works over the trusted unix
# socket.
PG_DSN = os.environ.get(
    "PG_DSN",
    f"host={os.path.expanduser('~/pg_hindi_test')} port=5433 "
    "dbname=transcriptions user=mediaplanet")


def now_iso() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


# ---------------------------------------------------------------------------
# Postgres shims
# ---------------------------------------------------------------------------
# Everything downstream calls con.execute(...) and treats the result as an
# iterable cursor with .fetchone()/.fetchall()/.lastrowid/.rowcount — that is
# sqlite3's API, not the DB-API's, and about 140 call sites depend on it. These
# two wrappers present the same shape over psycopg2 so those sites need no
# second spelling.

class _PgCursor:
    """sqlite3-cursor-shaped view of a psycopg2 cursor."""

    def __init__(self, cur, lastrowid=None, rows_only=False):
        self._cur = cur
        self.lastrowid = lastrowid
        # True once RETURNING id has been consumed: the caller's fetch would
        # otherwise come back empty and look like a failed write.
        self._spent = rows_only

    def fetchone(self):
        return None if self._spent else self._cur.fetchone()

    def fetchall(self):
        return [] if self._spent else self._cur.fetchall()

    def __iter__(self):
        return iter(()) if self._spent else iter(self._cur)

    @property
    def rowcount(self):
        return self._cur.rowcount


class _NullCursor:
    """Stands in for a statement Postgres does not need to run at all."""
    lastrowid = None
    rowcount = 0

    def fetchone(self):
        return None

    def fetchall(self):
        return []

    def __iter__(self):
        return iter(())


# Tables whose PK is a generated `id`. An INSERT into one of these gets
# RETURNING id appended so execute() can report a lastrowid the way sqlite3's
# cursor did — dashboard.add_keyword reads the new id straight back, and
# ingest needs each segment's id to pair with its text. psycopg2's own
# cursor.lastrowid is an OID and useless here.
_ID_TABLES = {
    "transcriptions", "keywords", "keyword_variants", "slots", "segments",
    "segment_corrections", "alerts", "name_findings", "translit_cache",
    "word_bank",
}
_INSERT_INTO = re.compile(r"\s*INSERT\s+INTO\s+(\w+)", re.IGNORECASE)


def _with_returning_id(sql):
    """The INSERT with RETURNING id appended, or None if it does not apply."""
    m = _INSERT_INTO.match(sql)
    if not m or m.group(1).lower() not in _ID_TABLES:
        return None
    if re.search(r"\bRETURNING\b", sql, re.IGNORECASE):
        return None
    return sql.rstrip().rstrip(";") + " RETURNING id"


class _PgConnection:
    """sqlite3-Connection-shaped view of a psycopg2 connection."""

    def __init__(self, raw):
        self._raw = raw

    def execute(self, sql, params=()):
        returning = _with_returning_id(sql)
        cur = self._raw.cursor(cursor_factory=psycopg2.extras.DictCursor)
        cur.execute(returning or sql, params)
        if returning:
            row = cur.fetchone()
            return _PgCursor(cur, lastrowid=(row[0] if row else None),
                             rows_only=True)
        return _PgCursor(cur)

    def executemany(self, sql, seq_of_params):
        """Batched write, sqlite3-style.

        Its absence was not loud: translit_cache.put_many() wraps its write in
        a broad `except Exception` so a failed cache write never costs a caller
        its results, so the missing method surfaced only as searches quietly
        never being cached — every new term re-paying ~30 s of transliteration
        forever. Worth remembering that the fallback path hid it.

        execute_batch, not psycopg2's own executemany: the latter sends one
        round trip per row, which on a few hundred cached spellings is the
        whole cost.
        """
        rows = list(seq_of_params or ())
        if not rows:
            return _NullCursor()
        cur = self._raw.cursor(cursor_factory=psycopg2.extras.DictCursor)
        psycopg2.extras.execute_batch(cur, sql, rows, page_size=500)
        return _PgCursor(cur, rows_only=True)

    def executescript(self, script):
        cur = self._raw.cursor()
        cur.execute(script)
        return _PgCursor(cur)

    def commit(self):
        self._raw.commit()

    def rollback(self):
        self._raw.rollback()

    def close(self):
        self._raw.close()

    @property
    def raw(self):
        return self._raw


def get_con(readonly=False):
    """A connection to the database.

    `readonly` only means "do not hold a transaction open": it turns autocommit
    on, so a long-lived reader cannot pin a snapshot or block a writer. It
    grants no write protection and is not a permission.
    """
    raw = psycopg2.connect(PG_DSN)
    raw.autocommit = readonly
    return _PgConnection(raw)


# The connection a `reader()` block has open on this thread, if any.
_local = threading.local()


@contextlib.contextmanager
def reader():
    """Serve every db.query() inside this block from ONE connection.

    Opening a connection means a TCP connect and a scram handshake. That is
    nothing per query and everything per SEARCH: resolving one term asks "is
    this spelling in the corpus?" once per candidate spelling, which is 156
    connections for `ambani` and 1,273 for `jyotir aditya scindia`.

    Read-only by contract. Writes keep opening their own connection, so a
    reader block never holds a transaction open across a caller's work and
    can never block ingest. Nesting is safe: an inner block reuses the outer
    connection and leaves closing it to whoever opened it.
    """
    if getattr(_local, "con", None) is not None:
        yield _local.con
        return
    con = get_con(readonly=True)
    _local.con = con
    try:
        yield con
    finally:
        _local.con = None
        con.close()


def query(sql, params=(), one=False):
    con = getattr(_local, "con", None)
    if con is not None:
        rows = con.execute(sql, params).fetchall()
    else:
        con = get_con(readonly=True)
        try:
            rows = con.execute(sql, params).fetchall()
        finally:
            con.close()
    if one:
        return dict(rows[0]) if rows else None
    return [dict(r) for r in rows]


def execute(sql, params=()):
    """Run one write statement; returns (lastrowid, rowcount)."""
    con = get_con()
    try:
        cur = con.execute(sql, params)
        con.commit()
        return cur.lastrowid, cur.rowcount
    finally:
        con.close()


def vocab_watermark():
    """Highest segment id segments_vocab was built from.

    Everything above it is corpus the matview has not seen, which is why
    search checks that range live rather than trusting the snapshot.
    """
    row = query("SELECT max_segment_id FROM vocab_state", one=True)
    return (row or {}).get("max_segment_id") or 0


def refresh_vocab():
    """Rebuild segments_vocab, the term list search and suggest.py read.

    It is a materialized view over ts_stat, so somebody has to refresh it —
    ingest does, on a timer. CONCURRENTLY so a refresh never blocks the
    searches reading it; that needs the unique index pg_schema.sql puts on
    (term).

    The watermark is read BEFORE the refresh and stored after. Taking it after
    would claim coverage of rows committed while ts_stat was running, and the
    tail check would then skip them — the one direction that loses recall.
    Claiming too little only costs a slightly wider live check.
    """
    con = get_con()
    try:
        row = con.execute("SELECT COALESCE(MAX(id), 0) AS m FROM segments").fetchone()
        high = row["m"] if row else 0
        con.commit()
        con.execute("REFRESH MATERIALIZED VIEW CONCURRENTLY segments_vocab")
        con.execute("UPDATE vocab_state SET max_segment_id=%s, refreshed_at=%s",
                    (high, now_iso()))
        con.commit()
        return high
    finally:
        con.close()


def purge_slot_segments(con, slot_id):
    """Remove a slot's transcript so it can be re-transcribed cleanly.
    Returns how many segments were removed. Caller commits.

    One DELETE is the whole job: segments.tsv is a GENERATED column, so the
    full-text index goes when the row goes, and alerts / segment_corrections /
    name_findings / llm_reviewed follow via ON DELETE CASCADE.

    Callers must go through here rather than resetting slots.status by hand —
    without the purge, the re-insert hits ux_segments_slot_seg and the whole
    slot fails.
    """
    cur = con.execute("DELETE FROM segments WHERE slot_id=%s", (slot_id,))
    return cur.rowcount


def init_pg_db():
    """Create the Postgres schema. Idempotent — every object is IF NOT EXISTS.

    Kept as a .sql file rather than a translated copy of DDL: the differences
    are structural (a GENERATED tsvector column instead of an FTS5 table, a
    matview instead of fts5vocab, identity columns instead of AUTOINCREMENT),
    and mechanical translation would obscure exactly the parts worth reading.
    """
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                        "pg_schema.sql")
    with open(path, encoding="utf-8") as fh:
        script = fh.read()
    con = get_con()
    try:
        con.executescript(script)
        con.commit()
    finally:
        con.close()


def init_dashboard_db():
    """Create the schema if it is not there. Idempotent."""
    init_pg_db()
