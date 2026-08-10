"""Shared SQLite helpers + dashboard schema.

The legacy tables (jobs, transcriptions) are created by app.init_db() and left
untouched. Everything the dashboard adds lives in the tables below, in the
same DB file so a single WAL handles both.
"""
import contextlib
import os
import sqlite3
import threading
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


# The connection a `reader()` block has open on this thread, if any.
_local = threading.local()


@contextlib.contextmanager
def reader():
    """Serve every db.query() inside this block from ONE connection.

    Opening a connection means three PRAGMAs and a lock probe against a file
    that ingest is writing to — around half a millisecond idle and a great
    deal more under a busy writer. That is nothing per query and everything
    per SEARCH: resolving one term asks "is this spelling in the corpus?"
    once per candidate spelling, which is 156 connections for `ambani` and
    1,273 for `jyotir aditya scindia`.

    Read-only by contract. Writes keep opening their own connection, so a
    reader block never holds a transaction open across a caller's work and
    can never block ingest. Nesting is safe: an inner block reuses the outer
    connection and leaves closing it to whoever opened it.
    """
    if getattr(_local, "con", None) is not None:
        yield _local.con
        return
    con = get_con()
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
  -- audio length; the recorder rarely reports it, so the worker fills it in
  -- from the decoded wav. Without it realtime-factor is uncomputable.
  duration_sec REAL,
  updated_at   TEXT,
  -- per-slot timing: started_at/finished_at bracket the whole dispatch,
  -- proc_sec is what the worker actually spent, fetch_sec the download.
  started_at   TEXT,
  finished_at  TEXT,
  proc_sec     REAL,
  fetch_sec    REAL,
  worker_pid   INTEGER,
  n_chunks     INTEGER,
  -- higher runs first. Continuous backfill sits at 0; work someone explicitly
  -- asked for via a queue job comes in above it so it isn't stuck behind a
  -- two-day backfill.
  priority     INTEGER NOT NULL DEFAULT 0,
  UNIQUE(channel_slug, date, basename)
);
CREATE INDEX IF NOT EXISTS idx_slots_status ON slots(status);
CREATE INDEX IF NOT EXISTS idx_slots_air    ON slots(air_time);

-- A queue job is one submission: "these channels, these dates, these hours".
-- It owns no work of its own — the work lives in `slots`, shared with
-- continuous ingest — so progress is always derived by counting its slots
-- (see job_slots). That means a job's numbers cannot drift out of sync with
-- reality the way a stored completed/total counter can.
CREATE TABLE IF NOT EXISTS queue_jobs (
  job_id      TEXT PRIMARY KEY,
  label       TEXT,
  language    TEXT,
  spec        TEXT,            -- JSON: {channels, dates, hours, mode}
  total_slots INTEGER NOT NULL DEFAULT 0,
  skipped     INTEGER NOT NULL DEFAULT 0,   -- already-done slots not re-run
  status      TEXT NOT NULL DEFAULT 'queued', -- queued|running|completed|cancelled|error
  created_at  TEXT,
  started_at  TEXT,
  finished_at TEXT,
  -- frozen at completion: summing the slots later would drift if another job
  -- re-runs one of them
  proc_sec    REAL,
  audio_sec   REAL,
  wall_sec    REAL
);
CREATE INDEX IF NOT EXISTS idx_queue_jobs_created ON queue_jobs(created_at);

-- Many-to-many on purpose. `slots` is uniquely keyed by
-- (channel_slug, date, basename), so a job covering an hour that ingest
-- already discovered must attach to that existing row rather than insert its
-- own. A slot can therefore belong to several jobs, and a scalar slots.job_id
-- would let a later job steal an earlier one's slot — the earlier job would
-- lose a member from its count and never reach completed.
CREATE TABLE IF NOT EXISTS job_slots (
  job_id   TEXT NOT NULL REFERENCES queue_jobs(job_id) ON DELETE CASCADE,
  slot_id  INTEGER NOT NULL REFERENCES slots(id) ON DELETE CASCADE,
  added_at TEXT,
  PRIMARY KEY (job_id, slot_id)
);
CREATE INDEX IF NOT EXISTS idx_job_slots_slot ON job_slots(slot_id);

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
-- Re-transcribing a slot must replace its segments, not add a second copy.
-- purge_slot_segments() clears the old rows first; this index is the backstop
-- that turns a missed purge into a loud failure instead of a silent duplicate.
CREATE UNIQUE INDEX IF NOT EXISTS ux_segments_slot_seg
  ON segments(slot_id, seg_index);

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

-- The index's own term list: (term, doc) where doc is the number of segments
-- containing the term. Storage-free — a view onto segments_fts, maintained by
-- FTS5 as it is written — and it is what suggest.py reads instead of counting
-- tokens over every transcript in Python. That scan cost 9.3 s at 118k
-- segments and was invalidated by every ingest; this is 0.6 s and grows with
-- the vocabulary rather than the corpus.
CREATE VIRTUAL TABLE IF NOT EXISTS segments_vocab
  USING fts5vocab(segments_fts, row);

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

-- One row per misspelled name or English term found in a segment, whoever
-- found it (entity_type says which kind: 'proper_noun' | 'english_word'):
-- an LLM review job ('llm', awaiting human approval), the word bank at ingest
-- time ('auto'), or a retro sweep ('retro'). The last two are already applied
-- when written — they only replay pairs a human approved earlier.
--
-- Unlike segment_corrections (the ByT5 audit, which annotates a separate
-- corrected_text copy) an approved finding rewrites segments.text itself, so
-- original_text snapshots the whole segment at apply time: that snapshot IS
-- the revert path, and it is why no separate history table exists.
CREATE TABLE IF NOT EXISTS name_findings (
  id            INTEGER PRIMARY KEY AUTOINCREMENT,
  segment_id    INTEGER NOT NULL REFERENCES segments(id) ON DELETE CASCADE,
  slot_id       INTEGER NOT NULL,
  -- denormalized like alerts, so the report never joins slots to filter
  channel_slug  TEXT NOT NULL,
  air_time      TEXT NOT NULL,   -- the SEGMENT's air time, not the slot's
  language      TEXT NOT NULL,
  word_index    INTEGER,
  char_start    INTEGER,
  wrong_word    TEXT NOT NULL,
  correct_word  TEXT NOT NULL,
  entity_type   TEXT,            -- person|company|place|other
  source        TEXT NOT NULL DEFAULT 'llm',      -- llm|auto|retro
  provider      TEXT,
  model         TEXT,
  -- no FK: jobs can be pruned without dropping their findings
  job_id        TEXT,
  status        TEXT NOT NULL DEFAULT 'pending',  -- pending|rejected|applied
  original_text TEXT,
  created_at    TEXT,
  reviewed_at   TEXT,
  applied_at    TEXT,
  -- also the idempotency key: re-running a review, or retro-applying a pair
  -- twice, must not double-report the same occurrence
  UNIQUE(segment_id, wrong_word, correct_word)
);
CREATE INDEX IF NOT EXISTS idx_findings_status ON name_findings(status);
CREATE INDEX IF NOT EXISTS idx_findings_air    ON name_findings(air_time);
CREATE INDEX IF NOT EXISTS idx_findings_pair   ON name_findings(wrong_word, correct_word);
CREATE INDEX IF NOT EXISTS idx_findings_job    ON name_findings(job_id);

-- Answers from the IndicXlit service, kept across restarts.
--
-- Both directions cost a beam search on a model this process does not host:
-- ~1.6 s to spell an English term in nine scripts, ~0.2 s per word to read a
-- native word back. They were cached in per-process dicts, so every dashboard
-- restart re-paid them in full, and the service itself caches only the reverse
-- direction. A search is the only thing in the app a human waits on, so the
-- answers live here instead.
--
--   ckey    the EXACT string sent to the service. Case-sensitive on purpose:
--           an ALL-CAPS token is read as an initialism (NDF -> एनडीएफ) and a
--           lowercase one as a word, and both are correct answers to different
--           questions. Folding the key would merge them into one wrong one.
--   lang    '' for 'xlit' (one answer covers every language); the IndicXlit
--           source code for 'roman'.
--   params  everything outside the key that changes the answer — topk, the
--           verification floor, and a schema version. A row is never wrong,
--           only unreachable, when a setting moves.
--   payload the RAW service response as JSON. Deliberately not the
--           post-processed variant list: pruning/stemming/conjunct-drop are
--           CODE, and caching their output would serve stale spellings after
--           every edit to those rules.
CREATE TABLE IF NOT EXISTS translit_cache (
  id         INTEGER PRIMARY KEY AUTOINCREMENT,
  kind       TEXT NOT NULL,
  ckey       TEXT NOT NULL,
  lang       TEXT NOT NULL DEFAULT '',
  params     TEXT NOT NULL,
  payload    TEXT NOT NULL,
  created_at TEXT,
  UNIQUE(kind, ckey, lang, params)
);

-- Approved wrong->right pairs, replayed against every new transcript for free
-- so the paid model is never asked the same question twice.
CREATE TABLE IF NOT EXISTS word_bank (
  id                  INTEGER PRIMARY KEY AUTOINCREMENT,
  language            TEXT NOT NULL,
  wrong_word          TEXT NOT NULL,
  correct_word        TEXT NOT NULL,
  entity_type         TEXT,
  enabled             INTEGER NOT NULL DEFAULT 1,
  source_finding_id   INTEGER,
  auto_applied_count  INTEGER NOT NULL DEFAULT 0,
  retro_applied_count INTEGER NOT NULL DEFAULT 0,
  created_at          TEXT,
  updated_at          TEXT,
  UNIQUE(language, wrong_word)
);

-- One paid LLM review submission: "these channels, this air-time range".
-- Progress is STORED here, unlike queue_jobs which derives it by counting
-- slots: a review job owns its segments exclusively for its lifetime, so a
-- counter cannot drift, and there is no shared row whose status could be
-- changed underneath it.
CREATE TABLE IF NOT EXISTS llm_review_jobs (
  job_id         TEXT PRIMARY KEY,
  label          TEXT,
  language       TEXT,
  spec           TEXT,   -- JSON: {channels, from, to}
  -- frozen at creation, not read from env at display time: findings must
  -- stay attributable to the model that actually produced them
  provider       TEXT,
  model          TEXT,
  status         TEXT NOT NULL DEFAULT 'queued', -- queued|running|completed|cancelled|error
  segments_total INTEGER NOT NULL DEFAULT 0,
  segments_done  INTEGER NOT NULL DEFAULT 0,
  findings_count INTEGER NOT NULL DEFAULT 0,
  input_tokens   INTEGER NOT NULL DEFAULT 0,
  output_tokens  INTEGER NOT NULL DEFAULT 0,
  cost_usd       REAL,
  error_msg      TEXT,
  created_at     TEXT,
  started_at     TEXT,
  finished_at    TEXT
);
CREATE INDEX IF NOT EXISTS idx_llm_jobs_created ON llm_review_jobs(created_at);

-- Segments already sent to the model. Kept out of `segments` so that forcing
-- a re-review is a DELETE rather than a column update, and so the marker
-- disappears with the segment when a slot is re-transcribed.
CREATE TABLE IF NOT EXISTS llm_reviewed (
  segment_id  INTEGER PRIMARY KEY REFERENCES segments(id) ON DELETE CASCADE,
  job_id      TEXT,
  model       TEXT,
  reviewed_at TEXT
);
"""


def purge_slot_segments(con, slot_id):
    """Remove a slot's transcript so it can be re-transcribed cleanly.
    Returns how many segments were removed. Caller commits.

    segments_fts is an external-content FTS5 table with no triggers, so
    deleting from `segments` does NOT remove the index entries — the old text
    would stay MATCH-able and search would keep returning the stale transcript.
    The 'delete' command form must be issued BEFORE the row goes away, and with
    the exact text that was indexed, or FTS5 corrupts its own postings.

    alerts and segment_corrections clean themselves up via ON DELETE CASCADE
    (PRAGMA foreign_keys is ON in get_con).
    """
    rows = con.execute(
        "SELECT id, text FROM segments WHERE slot_id=?", (slot_id,)).fetchall()
    for r in rows:
        con.execute("INSERT INTO segments_fts(segments_fts, rowid, text) "
                    "VALUES('delete', ?, ?)", (r["id"], r["text"]))
    con.execute("DELETE FROM segments WHERE slot_id=?", (slot_id,))
    return len(rows)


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
            # NULL parent = root keyword; children are "sub-keywords" that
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
            # Per-slot timing, so a finished slot/job can report elapsed time
            # and realtime factor instead of only an updated_at stamp.
            ("slots", "started_at",  "ALTER TABLE slots ADD COLUMN started_at TEXT"),
            ("slots", "finished_at", "ALTER TABLE slots ADD COLUMN finished_at TEXT"),
            ("slots", "proc_sec",    "ALTER TABLE slots ADD COLUMN proc_sec REAL"),
            ("slots", "fetch_sec",   "ALTER TABLE slots ADD COLUMN fetch_sec REAL"),
            ("slots", "worker_pid",  "ALTER TABLE slots ADD COLUMN worker_pid INTEGER"),
            ("slots", "n_chunks",    "ALTER TABLE slots ADD COLUMN n_chunks INTEGER"),
            ("slots", "priority",
             "ALTER TABLE slots ADD COLUMN priority INTEGER NOT NULL DEFAULT 0"),
        ):
            cols = [r[1] for r in con.execute(f"PRAGMA table_info({table})")]
            if col not in cols:
                con.execute(ddl)
                print(f"[db] added column {table}.{col}")

        # Indexes over columns added above must be created HERE, not in DDL:
        # executescript(DDL) runs before the loop, so on an existing database
        # the column would not exist yet and the whole script would fail.
        con.execute("CREATE INDEX IF NOT EXISTS idx_slots_dispatch "
                    "ON slots(status, priority DESC, air_time)")
        # Sub-keyword lookups walk parent_id (every keyword-group filter on
        # Alerts and Search), and deleting a keyword or one of its spellings
        # deletes its alerts by keyword_id — which the UNIQUE(segment_id,
        # keyword_id) autoindex cannot serve, keyword_id not being its prefix.
        con.execute("CREATE INDEX IF NOT EXISTS idx_keywords_parent "
                    "ON keywords(parent_id)")
        con.execute("CREATE INDEX IF NOT EXISTS idx_alerts_keyword "
                    "ON alerts(keyword_id)")
        con.commit()
    finally:
        con.close()
