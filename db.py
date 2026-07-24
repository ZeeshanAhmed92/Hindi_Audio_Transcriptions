"""Shared SQLite helpers + dashboard schema.

The legacy tables (jobs, transcriptions) are created by app.init_db() and left
untouched. Everything the dashboard adds lives in the tables below, in the
same DB file so a single WAL handles both.
"""
import os
import sqlite3
from datetime import datetime

DB_PATH = os.environ.get("TRANSCRIPTION_DB_PATH", "./transcriptions.db")


def now_iso() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def get_con() -> sqlite3.Connection:
    con = sqlite3.connect(DB_PATH, timeout=15)
    con.row_factory = sqlite3.Row
    con.execute("PRAGMA journal_mode=WAL")
    con.execute("PRAGMA busy_timeout=15000")
    con.execute("PRAGMA foreign_keys=ON")
    return con


def query(sql, params=(), one=False):
    con = get_con()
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


DDL = """
CREATE TABLE IF NOT EXISTS channel_config (
  slug        TEXT PRIMARY KEY,
  name        TEXT,
  recorder_id INTEGER,
  language    TEXT NOT NULL DEFAULT 'hindi',
  enabled     INTEGER NOT NULL DEFAULT 0,
  updated_at  TEXT
);

CREATE TABLE IF NOT EXISTS keywords (
  id        INTEGER PRIMARY KEY AUTOINCREMENT,
  keyword   TEXT NOT NULL UNIQUE COLLATE NOCASE,
  severity  TEXT NOT NULL DEFAULT 'medium',
  enabled   INTEGER NOT NULL DEFAULT 1,
  whole_word INTEGER NOT NULL DEFAULT 0,
  parent_id INTEGER REFERENCES keywords(id) ON DELETE CASCADE,
  created_at TEXT
);

CREATE TABLE IF NOT EXISTS keyword_variants (
  id         INTEGER PRIMARY KEY AUTOINCREMENT,
  keyword_id INTEGER NOT NULL REFERENCES keywords(id) ON DELETE CASCADE,
  language   TEXT NOT NULL,
  variant    TEXT NOT NULL,
  custom     INTEGER NOT NULL DEFAULT 0,
  UNIQUE(keyword_id, language, variant)
);

CREATE TABLE IF NOT EXISTS slots (
  id           INTEGER PRIMARY KEY AUTOINCREMENT,
  channel_slug TEXT NOT NULL,
  date         TEXT NOT NULL,
  basename     TEXT NOT NULL,
  air_time     TEXT NOT NULL,
  language     TEXT NOT NULL,
  status       TEXT NOT NULL DEFAULT 'pending',
  attempts     INTEGER NOT NULL DEFAULT 0,
  error_msg    TEXT,
  source_ref   TEXT,
  duration_sec REAL,
  updated_at   TEXT,
  UNIQUE(channel_slug, date, basename)
);
CREATE INDEX IF NOT EXISTS idx_slots_status ON slots(status);
CREATE INDEX IF NOT EXISTS idx_slots_air    ON slots(air_time);

CREATE TABLE IF NOT EXISTS segments (
  id        INTEGER PRIMARY KEY AUTOINCREMENT,
  slot_id   INTEGER NOT NULL REFERENCES slots(id) ON DELETE CASCADE,
  seg_index INTEGER NOT NULL,
  start_sec REAL NOT NULL,
  end_sec   REAL NOT NULL,
  text      TEXT NOT NULL,
  -- ByT5-corrected copy of `text` (Hindi only); NULL = uncorrected/identical.
  -- `text` is never overwritten, so revert is always available.
  corrected_text TEXT
);
CREATE INDEX IF NOT EXISTS idx_segments_slot ON segments(slot_id);

-- The correction dictionary: one row per word ByT5 changed, locating it in
-- the ORIGINAL text so a correction is auditable and revertible.
CREATE TABLE IF NOT EXISTS segment_corrections (
  id             INTEGER PRIMARY KEY AUTOINCREMENT,
  segment_id     INTEGER NOT NULL REFERENCES segments(id) ON DELETE CASCADE,
  word_index     INTEGER NOT NULL,
  char_start     INTEGER,
  original_word  TEXT NOT NULL,
  corrected_word TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_segcorr_seg ON segment_corrections(segment_id);

-- categories: default unicode61 treats Indic vowel signs (Mn/Mc) as token
-- separators, shredding words into consonant fragments and making MATCH
-- wildly over-broad. Adding Mn/Mc keeps whole words as tokens.
CREATE VIRTUAL TABLE IF NOT EXISTS segments_fts USING fts5(
  text, content='segments', content_rowid='id',
  tokenize="unicode61 remove_diacritics 2 categories 'L* N* Co Mn Mc'"
);

CREATE TABLE IF NOT EXISTS alerts (
  id              INTEGER PRIMARY KEY AUTOINCREMENT,
  segment_id      INTEGER NOT NULL REFERENCES segments(id) ON DELETE CASCADE,
  slot_id         INTEGER NOT NULL,
  keyword_id      INTEGER NOT NULL REFERENCES keywords(id) ON DELETE CASCADE,
  matched_variant TEXT NOT NULL,
  channel_slug    TEXT NOT NULL,
  air_time        TEXT NOT NULL,
  offset_sec      REAL NOT NULL,
  severity        TEXT NOT NULL,
  status          TEXT NOT NULL DEFAULT 'new',
  match_type      TEXT NOT NULL DEFAULT 'exact',
  -- whether the match was found in the original or the corrected transcript
  match_source    TEXT NOT NULL DEFAULT 'original',
  created_at      TEXT,
  UNIQUE(segment_id, keyword_id)
);
CREATE INDEX IF NOT EXISTS idx_alerts_time ON alerts(air_time);
CREATE INDEX IF NOT EXISTS idx_alerts_chan ON alerts(channel_slug);
"""


def init_dashboard_db():
    con = get_con()
    try:
        # Migrate a segments_fts built with the old Indic-hostile tokenizer:
        # drop and rebuild from the segments table.
        row = con.execute("SELECT sql FROM sqlite_master WHERE name='segments_fts'").fetchone()
        if row and "categories" not in (row["sql"] or ""):
            con.execute("DROP TABLE segments_fts")
            con.commit()
        con.executescript(DDL)
        if row and "categories" not in (row["sql"] or ""):
            con.execute("INSERT INTO segments_fts (rowid, text) "
                        "SELECT id, text FROM segments")
            print(f"[db] rebuilt segments_fts with Indic-aware tokenizer "
                  f"({con.execute('SELECT COUNT(*) FROM segments').fetchone()[0]} rows)")
        # Column migrations for tables created before these features existed
        # (CREATE TABLE IF NOT EXISTS never alters an existing table).
        for table, col, ddl in (
            ("keywords", "whole_word",
             "ALTER TABLE keywords ADD COLUMN whole_word INTEGER NOT NULL DEFAULT 0"),
            ("keyword_variants", "custom",
             "ALTER TABLE keyword_variants ADD COLUMN custom INTEGER NOT NULL DEFAULT 0"),
            # NULL parent = root keyword; children are "related terms" that
            # inherit severity/enabled/whole_word and roll up in the UI.
            ("keywords", "parent_id",
             "ALTER TABLE keywords ADD COLUMN parent_id INTEGER "
             "REFERENCES keywords(id) ON DELETE CASCADE"),
            # which matching tier produced the alert:
            # 'exact' | 'phonetic' | 'fuzzy' (fuzzy shows an ≈ badge)
            ("alerts", "match_type",
             "ALTER TABLE alerts ADD COLUMN match_type TEXT NOT NULL DEFAULT 'exact'"),
            # ByT5-corrected copy of a segment's text (Hindi only), and whether
            # an alert was matched in the original or the corrected transcript.
            ("segments", "corrected_text",
             "ALTER TABLE segments ADD COLUMN corrected_text TEXT"),
            ("alerts", "match_source",
             "ALTER TABLE alerts ADD COLUMN match_source TEXT NOT NULL DEFAULT 'original'"),
        ):
            cols = [r[1] for r in con.execute(f"PRAGMA table_info({table})")]
            if col not in cols:
                con.execute(ddl)
                print(f"[db] added column {table}.{col}")
        con.commit()
    finally:
        con.close()
