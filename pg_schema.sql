-- Postgres port of the schema in db.py (DDL) and app.init_db().
--
-- Loaded by scripts/pg_migrate.py and by db.init_dashboard_db() when
-- DB_BACKEND=postgres. SQLite remains the default backend and is untouched by
-- anything in this file.
--
-- Three deliberate departures from the SQLite schema, each forced by a real
-- difference between the engines:
--
--  1. segments_fts (external-content FTS5) becomes a GENERATED tsvector column
--     on `segments`, so there is no second table to keep in step. The whole
--     "delete the OLD text from the index BEFORE the row changes or FTS5
--     corrupts its postings" discipline that ingest.py, wordbank.py and
--     db.purge_slot_segments observe simply does not exist here: the column is
--     recomputed by the engine on every INSERT and UPDATE of segments.text.
--
--  2. segments_vocab (fts5vocab) becomes a materialized view over ts_stat.
--     fts5vocab is free because FTS5 already maintains the term list; Postgres
--     has no equivalent, and ts_stat is a full scan of the tsvector column.
--     A matview makes suggest.py's read cheap and pays the scan on REFRESH.
--     See pg_refresh_vocab() below for the staleness contract.
--
--  3. Timestamp columns stay TEXT, not timestamptz. Every one of them holds
--     'YYYY-MM-DD HH:MM:SS' written by db.now_iso(), and the application
--     compares and ORDERs them as strings. That is lexicographically correct
--     for this format, and keeping TEXT means query results come back as the
--     same Python strings on both backends — a real timestamptz would hand
--     back datetime objects and change every template that renders one.

CREATE EXTENSION IF NOT EXISTS unaccent;
CREATE EXTENSION IF NOT EXISTS pg_trgm;
CREATE EXTENSION IF NOT EXISTS citext;


-- ---------------------------------------------------------------------------
-- Full-text normalisation
-- ---------------------------------------------------------------------------
-- This must reproduce, exactly, what the FTS5 tokenizer
--     unicode61 remove_diacritics 2 categories 'L* N* Co Mn Mc'
-- does, or the two backends answer the same search differently. Verified
-- against SQLite term by term:
--
--   * case is folded            Modi   -> modi          (to_tsvector 'simple')
--   * LATIN diacritics fold     café   -> cafe          (unaccent)
--   * INDIC marks are KEPT      फ़ैसला != फैसला          (unaccent leaves
--     U+093C alone, and 'simple' keeps Mn/Mc inside the word)
--
-- That last one is the point. Adding Mn/Mc to `categories` makes the nukta a
-- token character in FTS5, so a nukta spelling and a bare one are DIFFERENT
-- terms and neither finds the other. Postgres agrees, for its own reasons.
-- Anything that "helpfully" folded the nukta here would silently make the two
-- backends disagree on exactly the spellings this corpus is worst at.
--
-- Two pieces do that job, and they are split this way because one of them must
-- NOT run over a query string.
--
-- (1) fts_norm() — punctuation. Postgres' parser is cleverer than FTS5's
--     tokenizer and that cleverness is the problem: left alone it reads
--     'americangreed.cnbc.com' as ONE host token and 'hyper-personalization'
--     as a compound, where FTS5 splits both. Measured on this corpus that was
--     4,510 terms Postgres had and SQLite did not, and 205 the other way, so
--     `americangreed` found the segment on one backend and nothing on the
--     other. Blanking ASCII punctuation first makes the parser see what FTS5
--     saw.
--
--     ASCII only, and by translate() rather than a character class, because
--     the obvious spellings are all wrong here: under this cluster's C.UTF-8
--     both [[:alnum:]] and [[:punct:]] classify U+093C NUKTA and the vowel
--     signs as punctuation, so either one shatters करोड़ into करोड and
--     फ़ैसला into two tokens. Anything at or above U+0080 is left alone, which
--     is safe: the Devanagari danda and its neighbours are already sentence
--     separators to Postgres' parser, exactly as they are to FTS5's.
--
-- (2) the `hindi_fts` configuration — case and diacritics. unaccent sits in
--     the dictionary chain rather than being called as a function so that
--     to_tsvector AND to_tsquery both apply it, per lexeme. Calling it on a
--     query string instead would eat the tsquery operators.
CREATE OR REPLACE FUNCTION fts_norm(t text) RETURNS text
    LANGUAGE sql IMMUTABLE STRICT PARALLEL SAFE
    AS $$ SELECT translate($1, '!"#$%&''()*+,-./:;<=>?@[\]^_`{|}~',
                               '                                ') $$;

DO $$
BEGIN
    IF NOT EXISTS (SELECT 1 FROM pg_ts_config WHERE cfgname = 'hindi_fts') THEN
        CREATE TEXT SEARCH CONFIGURATION hindi_fts (COPY = simple);
        ALTER TEXT SEARCH CONFIGURATION hindi_fts
            ALTER MAPPING FOR asciiword, asciihword, hword_asciipart,
                              word, hword, hword_part, numword, numhword,
                              hword_numpart, int, uint, float, sfloat, version
            WITH unaccent, simple;
    END IF;
END
$$;


-- ---------------------------------------------------------------------------
-- Legacy tables (app.init_db)
-- ---------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS jobs (
  job_id          TEXT PRIMARY KEY,
  status          TEXT NOT NULL DEFAULT 'queued',
  language        TEXT,
  total_files     INTEGER DEFAULT 0,
  completed_files INTEGER DEFAULT 0,
  created_at      TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS transcriptions (
  id          BIGINT GENERATED BY DEFAULT AS IDENTITY PRIMARY KEY,
  job_id      TEXT NOT NULL REFERENCES jobs(job_id),
  channel     TEXT NOT NULL,
  filename    TEXT NOT NULL,
  date        TEXT NOT NULL,
  recorded_at TEXT,
  content     TEXT NOT NULL,
  file_status TEXT NOT NULL DEFAULT 'success',
  error_msg   TEXT,
  saved_at    TEXT NOT NULL,
  UNIQUE (job_id, channel, filename, date)
);
CREATE INDEX IF NOT EXISTS idx_t_job     ON transcriptions(job_id);
CREATE INDEX IF NOT EXISTS idx_t_channel ON transcriptions(channel);


-- ---------------------------------------------------------------------------
-- Dashboard tables (db.DDL)
-- ---------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS channel_config (
  slug        TEXT PRIMARY KEY,
  name        TEXT,
  recorder_id INTEGER,
  language    TEXT NOT NULL DEFAULT 'hindi',
  enabled     INTEGER NOT NULL DEFAULT 0,
  updated_at  TEXT
);

-- keyword is citext, which is what SQLite's `COLLATE NOCASE` bought: the
-- UNIQUE constraint rejects a second "Modi" for an existing "modi", and
-- dashboard.py's `WHERE keyword=? COLLATE NOCASE` duplicate check keeps
-- working once the dialect layer drops the COLLATE clause Postgres cannot
-- parse.
CREATE TABLE IF NOT EXISTS keywords (
  id         BIGINT GENERATED BY DEFAULT AS IDENTITY PRIMARY KEY,
  keyword    CITEXT NOT NULL UNIQUE,
  severity   TEXT NOT NULL DEFAULT 'medium',
  enabled    INTEGER NOT NULL DEFAULT 1,
  whole_word INTEGER NOT NULL DEFAULT 0,
  parent_id  BIGINT REFERENCES keywords(id) ON DELETE CASCADE,
  created_at TEXT
);

CREATE TABLE IF NOT EXISTS keyword_variants (
  id         BIGINT GENERATED BY DEFAULT AS IDENTITY PRIMARY KEY,
  keyword_id BIGINT NOT NULL REFERENCES keywords(id) ON DELETE CASCADE,
  language   TEXT NOT NULL,
  variant    TEXT NOT NULL,
  custom     INTEGER NOT NULL DEFAULT 0,
  UNIQUE(keyword_id, language, variant)
);

CREATE TABLE IF NOT EXISTS slots (
  id           BIGINT GENERATED BY DEFAULT AS IDENTITY PRIMARY KEY,
  channel_slug TEXT NOT NULL,
  date         TEXT NOT NULL,
  basename     TEXT NOT NULL,
  air_time     TEXT NOT NULL,
  language     TEXT NOT NULL,
  status       TEXT NOT NULL DEFAULT 'pending',
  attempts     INTEGER NOT NULL DEFAULT 0,
  error_msg    TEXT,
  source_ref   TEXT,
  duration_sec DOUBLE PRECISION,
  updated_at   TEXT,
  started_at   TEXT,
  finished_at  TEXT,
  proc_sec     DOUBLE PRECISION,
  fetch_sec    DOUBLE PRECISION,
  worker_pid   INTEGER,
  n_chunks     INTEGER,
  priority     INTEGER NOT NULL DEFAULT 0,
  UNIQUE(channel_slug, date, basename)
);
CREATE INDEX IF NOT EXISTS idx_slots_status   ON slots(status);
CREATE INDEX IF NOT EXISTS idx_slots_air      ON slots(air_time);
CREATE INDEX IF NOT EXISTS idx_slots_dispatch ON slots(status, priority DESC, air_time);

CREATE TABLE IF NOT EXISTS queue_jobs (
  job_id      TEXT PRIMARY KEY,
  label       TEXT,
  language    TEXT,
  spec        TEXT,
  total_slots INTEGER NOT NULL DEFAULT 0,
  skipped     INTEGER NOT NULL DEFAULT 0,
  status      TEXT NOT NULL DEFAULT 'queued',
  created_at  TEXT,
  started_at  TEXT,
  finished_at TEXT,
  proc_sec    DOUBLE PRECISION,
  audio_sec   DOUBLE PRECISION,
  wall_sec    DOUBLE PRECISION
);
CREATE INDEX IF NOT EXISTS idx_queue_jobs_created ON queue_jobs(created_at);

CREATE TABLE IF NOT EXISTS job_slots (
  job_id   TEXT NOT NULL REFERENCES queue_jobs(job_id) ON DELETE CASCADE,
  slot_id  BIGINT NOT NULL REFERENCES slots(id) ON DELETE CASCADE,
  added_at TEXT,
  PRIMARY KEY (job_id, slot_id)
);
CREATE INDEX IF NOT EXISTS idx_job_slots_slot ON job_slots(slot_id);

-- `tsv` replaces the segments_fts table outright. GENERATED ... STORED means
-- the engine owns it: an INSERT, an UPDATE of text, or a DELETE keeps the
-- index correct with no cooperation from the caller, which is why the FTS
-- bookkeeping in ingest.py/wordbank.py is skipped on this backend rather than
-- translated.
CREATE TABLE IF NOT EXISTS segments (
  id        BIGINT GENERATED BY DEFAULT AS IDENTITY PRIMARY KEY,
  slot_id   BIGINT NOT NULL REFERENCES slots(id) ON DELETE CASCADE,
  seg_index INTEGER NOT NULL,
  start_sec DOUBLE PRECISION NOT NULL,
  end_sec   DOUBLE PRECISION NOT NULL,
  text      TEXT NOT NULL,
  corrected_text TEXT,
  tsv       tsvector GENERATED ALWAYS AS (to_tsvector('hindi_fts', fts_norm(text))) STORED
);
CREATE INDEX IF NOT EXISTS idx_segments_slot ON segments(slot_id);
CREATE UNIQUE INDEX IF NOT EXISTS ux_segments_slot_seg ON segments(slot_id, seg_index);
CREATE INDEX IF NOT EXISTS idx_segments_tsv ON segments USING GIN (tsv);

CREATE TABLE IF NOT EXISTS segment_corrections (
  id             BIGINT GENERATED BY DEFAULT AS IDENTITY PRIMARY KEY,
  segment_id     BIGINT NOT NULL REFERENCES segments(id) ON DELETE CASCADE,
  word_index     INTEGER NOT NULL,
  char_start     INTEGER,
  original_word  TEXT NOT NULL,
  corrected_word TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_segcorr_seg ON segment_corrections(segment_id);

CREATE TABLE IF NOT EXISTS alerts (
  id              BIGINT GENERATED BY DEFAULT AS IDENTITY PRIMARY KEY,
  segment_id      BIGINT NOT NULL REFERENCES segments(id) ON DELETE CASCADE,
  slot_id         BIGINT NOT NULL,
  keyword_id      BIGINT NOT NULL REFERENCES keywords(id) ON DELETE CASCADE,
  matched_variant TEXT NOT NULL,
  channel_slug    TEXT NOT NULL,
  air_time        TEXT NOT NULL,
  offset_sec      DOUBLE PRECISION NOT NULL,
  severity        TEXT NOT NULL,
  status          TEXT NOT NULL DEFAULT 'new',
  match_type      TEXT NOT NULL DEFAULT 'exact',
  match_source    TEXT NOT NULL DEFAULT 'original',
  created_at      TEXT,
  UNIQUE(segment_id, keyword_id)
);
CREATE INDEX IF NOT EXISTS idx_alerts_time    ON alerts(air_time);
CREATE INDEX IF NOT EXISTS idx_alerts_chan    ON alerts(channel_slug);
CREATE INDEX IF NOT EXISTS idx_alerts_keyword ON alerts(keyword_id);

-- Alerts are matched the way the Search page matches (matcher.py, "Alerts,
-- matched the way the Search page matches"). A keyword is resolved by Search's
-- own resolver into one full-text query per tab — exact / close / distant — and
-- stored here, with the spellings behind each tab, so a new recording is
-- matched without asking the transliteration service anything and the Keywords
-- page can show what a keyword actually alerts on. swept_at: when the archive
-- was last brought in line with these queries; a plan resolved after its last
-- sweep is swept again (a reboot mid-sweep loses time, not history).
CREATE TABLE IF NOT EXISTS keyword_plans (
  keyword_id   BIGINT PRIMARY KEY REFERENCES keywords(id) ON DELETE CASCADE,
  pairs        TEXT NOT NULL,          -- JSON [[tab 0-2, tsquery], ...]
  spellings    TEXT NOT NULL,          -- JSON {spelling: {band, why, score}}
  source       TEXT,
  resolved_at  TEXT,
  swept_at     TEXT,
  sweep_counts TEXT                    -- JSON {exact: n, close: n, distant: n}
);

-- Spellings an operator removed from a keyword. Never used again by that
-- keyword's search, whichever route would have produced them.
CREATE TABLE IF NOT EXISTS keyword_removed_spellings (
  keyword_id BIGINT NOT NULL REFERENCES keywords(id) ON DELETE CASCADE,
  spelling   TEXT NOT NULL,
  created_at TEXT,
  PRIMARY KEY (keyword_id, spelling)
);

-- Alerts a sweep took away because the keyword's search no longer finds the
-- chunk — kept, not dropped: the first sweep after the switch removes the old
-- edit-distance guesses (1,091 on 2026-09-17), and a person may want to look.
CREATE TABLE IF NOT EXISTS alerts_removed (
  id              BIGINT,
  segment_id      BIGINT,
  slot_id         BIGINT,
  keyword_id      BIGINT,
  matched_variant TEXT,
  channel_slug    TEXT,
  air_time        TEXT,
  offset_sec      DOUBLE PRECISION,
  severity        TEXT,
  status          TEXT,
  match_type      TEXT,
  match_source    TEXT,
  created_at      TEXT,
  removed_at      TEXT,
  removed_reason  TEXT
);

CREATE TABLE IF NOT EXISTS name_findings (
  id            BIGINT GENERATED BY DEFAULT AS IDENTITY PRIMARY KEY,
  segment_id    BIGINT NOT NULL REFERENCES segments(id) ON DELETE CASCADE,
  slot_id       BIGINT NOT NULL,
  channel_slug  TEXT NOT NULL,
  air_time      TEXT NOT NULL,
  language      TEXT NOT NULL,
  word_index    INTEGER,
  char_start    INTEGER,
  wrong_word    TEXT NOT NULL,
  correct_word  TEXT NOT NULL,
  entity_type   TEXT,
  source        TEXT NOT NULL DEFAULT 'llm',
  provider      TEXT,
  model         TEXT,
  job_id        TEXT,
  status        TEXT NOT NULL DEFAULT 'pending',
  original_text TEXT,
  created_at    TEXT,
  reviewed_at   TEXT,
  applied_at    TEXT,
  UNIQUE(segment_id, wrong_word, correct_word)
);
CREATE INDEX IF NOT EXISTS idx_findings_status ON name_findings(status);
CREATE INDEX IF NOT EXISTS idx_findings_air    ON name_findings(air_time);
CREATE INDEX IF NOT EXISTS idx_findings_pair   ON name_findings(wrong_word, correct_word);
CREATE INDEX IF NOT EXISTS idx_findings_job    ON name_findings(job_id);

CREATE TABLE IF NOT EXISTS translit_cache (
  id         BIGINT GENERATED BY DEFAULT AS IDENTITY PRIMARY KEY,
  kind       TEXT NOT NULL,
  ckey       TEXT NOT NULL,
  lang       TEXT NOT NULL DEFAULT '',
  params     TEXT NOT NULL,
  payload    TEXT NOT NULL,
  created_at TEXT,
  UNIQUE(kind, ckey, lang, params)
);

-- A search worth running again: its chips and the filters around them, under a
-- name. Server-side rather than in the browser because the operators share a
-- console and a shift hands over — a saved search that lived in one tab's
-- storage would be gone by morning.
CREATE TABLE IF NOT EXISTS saved_searches (
  id         BIGINT GENERATED BY DEFAULT AS IDENTITY PRIMARY KEY,
  name       TEXT NOT NULL,
  spec       TEXT NOT NULL,          -- JSON: terms, channels, keywords, dates…
  created_at TEXT,
  used_at    TEXT,
  UNIQUE(name)
);

CREATE TABLE IF NOT EXISTS word_bank (
  id                  BIGINT GENERATED BY DEFAULT AS IDENTITY PRIMARY KEY,
  language            TEXT NOT NULL,
  wrong_word          TEXT NOT NULL,
  correct_word        TEXT NOT NULL,
  entity_type         TEXT,
  enabled             INTEGER NOT NULL DEFAULT 1,
  source_finding_id   BIGINT,
  auto_applied_count  INTEGER NOT NULL DEFAULT 0,
  retro_applied_count INTEGER NOT NULL DEFAULT 0,
  created_at          TEXT,
  updated_at          TEXT,
  UNIQUE(language, wrong_word)
);

-- Added after the table shipped. retro_applied_count is a running total, so a
-- sweep that found nothing and a sweep that was never run both read 0 and the
-- operator had no way to tell "Apply to past" had finished — or failed, since
-- retro_apply swallows its exceptions into a log line. These describe the last
-- run itself.
ALTER TABLE word_bank ADD COLUMN IF NOT EXISTS retro_last_at       TEXT;
ALTER TABLE word_bank ADD COLUMN IF NOT EXISTS retro_last_count    INTEGER;
ALTER TABLE word_bank ADD COLUMN IF NOT EXISTS retro_last_segments INTEGER;
ALTER TABLE word_bank ADD COLUMN IF NOT EXISTS retro_last_error    TEXT;

-- The Excel upload path (wordbank.import_pairs). A pair used to be able to
-- arrive only one way — an operator approving one LLM finding on one segment —
-- and these two columns describe the second way.
--
-- english_spelling is the operator's OWN roman form of the word, not a machine
-- reading: the pages romanise a pair through the transliteration service for
-- display, and that service answers with a phonetic guess ("mahindara"), not
-- with the name as the company writes it. A sheet prepared by hand knows the
-- real spelling, so when it is there it is what the page shows.
--
-- source says how the pair got in, because the two ways carry very different
-- weight. A review-approved pair was read in context by a human against one
-- transcript chunk; an uploaded one was typed into a spreadsheet and may never
-- have been seen in a transcript at all. NULL is the pre-upload past, all of
-- which came from review.
ALTER TABLE word_bank ADD COLUMN IF NOT EXISTS english_spelling    TEXT;
ALTER TABLE word_bank ADD COLUMN IF NOT EXISTS source              TEXT;

-- Undo (wordbank.undo_pair). A sweep rewrites transcripts in place across the
-- whole archive, and until these existed the only record that it had happened
-- was retro_last_*, which an undo would have had to erase — leaving a pair
-- that had rewritten 46 segments and then taken it back looking exactly like
-- one that was never swept at all. Kept beside retro_last_* rather than
-- replacing them so the page can say which happened more recently.
ALTER TABLE word_bank ADD COLUMN IF NOT EXISTS retro_undone_at     TEXT;
ALTER TABLE word_bank ADD COLUMN IF NOT EXISTS retro_undone_count  INTEGER;

-- Upload checks (wordbank._check_rows). An uploaded row that fails a check is
-- saved switched OFF with the reason here, so the pair waits for a person
-- instead of rewriting transcripts on arrival. Measured on a 34,670-row sheet
-- of generated variants: 86.5% of the changes it would have made were damage
-- (ट्रेन -> ट्रेन्ट alone, 8,469 chunks). Cleared when someone switches the
-- pair on, which is the review.
ALTER TABLE word_bank ADD COLUMN IF NOT EXISTS review_note         TEXT;

-- The Word Bank page reads the bank a page at a time in this order; with a
-- sheet at the Excel limit the bank is a million rows, and without the index
-- every page would sort all of them.
CREATE INDEX IF NOT EXISTS idx_word_bank_updated ON word_bank (updated_at DESC, id DESC);

-- An upload being checked (wordbank.start_import): one row per sheet row, with
-- what the plan and the checks decided. A sheet of 1,048,575 rows is planned
-- here in SQL and saved from here in blocks, instead of living in the
-- dashboard's memory — which is also the transcription pipeline's. UNLOGGED:
-- it is scratch that the job can always rebuild from the file, so it is not
-- worth write-ahead log on a disk the ASR governor watches. Rows go when the
-- job is discarded, replaced or two hours old.
CREATE UNLOGGED TABLE IF NOT EXISTS word_bank_import_rows (
  job_id                 TEXT     NOT NULL,
  row_no                 INTEGER  NOT NULL,
  wrong                  TEXT     NOT NULL,
  correct                TEXT     NOT NULL,
  english                TEXT     NOT NULL,
  language               TEXT     NOT NULL,
  action                 TEXT     NOT NULL,   -- new | update | unchanged | skipped
  reason                 TEXT     NOT NULL DEFAULT '',
  warn                   TEXT     NOT NULL DEFAULT '',
  script_ok              SMALLINT NOT NULL DEFAULT 1,
  was_enabled            SMALLINT,           -- NULL: not in the bank yet
  hold                   SMALLINT NOT NULL DEFAULT 0,
  check_codes            TEXT     NOT NULL DEFAULT '',
  checks                 TEXT     NOT NULL DEFAULT '',   -- joined with \x1f
  in_transcripts         INTEGER,
  correct_in_transcripts INTEGER,
  would_change           INTEGER,
  examples               TEXT     NOT NULL DEFAULT '',   -- joined with \x1f
  PRIMARY KEY (job_id, row_no)
);
CREATE INDEX IF NOT EXISTS idx_word_bank_import_key
    ON word_bank_import_rows (job_id, language, wrong);


-- ---------------------------------------------------------------------------
-- segments_vocab: the term list suggest.py reads
-- ---------------------------------------------------------------------------
-- Same two columns fts5vocab(row) exposes — (term, doc), doc being the number
-- of SEGMENTS containing the term, not the number of occurrences. ts_stat
-- reports both, so `ndoc` is the one to keep.
--
-- STALENESS: unlike fts5vocab this is a snapshot. suggest.py already tolerates
-- a vocabulary up to VOCAB_MIN_REFRESH_SEC (60s) old by design, and it detects
-- corpus change through vocab_stamp() — COUNT(*)/MAX(id) of segments, read
-- from the live table, not from here. So a stale matview costs recall of very
-- recent words in the fuzzy tiers and nothing else. db.refresh_vocab() drives
-- the REFRESH; ingest calls it on a 10-minute timer when segments are new.
CREATE MATERIALIZED VIEW IF NOT EXISTS segments_vocab AS
  SELECT word AS term, ndoc AS doc FROM ts_stat('SELECT tsv FROM segments');
CREATE UNIQUE INDEX IF NOT EXISTS ux_segments_vocab_term ON segments_vocab(term);

-- Watermark for segments_vocab: the highest segment id the matview was built
-- from. Search needs it to stay EXACT while still using the matview.
--
-- The matview answers "does this spelling appear anywhere" by index lookup in
-- 0.3 ms, where asking `segments` directly costs 240 ms per spelling that is
-- ABSENT (Postgres must scan to prove a negative) — and a search asks that 156
-- times for `ambani`, 1,273 for `jyotir aditya scindia`. But a matview is a
-- snapshot, and a spelling judged absent that is merely NEW would make its
-- segments unfindable, which is a recall bug, not a ranking one.
--
-- So presence = "in the matview" OR "in the segments added since it was built",
-- and this row says where that boundary is.
CREATE TABLE IF NOT EXISTS vocab_state (
  only_row     BOOLEAN PRIMARY KEY DEFAULT TRUE CHECK (only_row),
  max_segment_id BIGINT NOT NULL DEFAULT 0,
  refreshed_at TEXT
);
INSERT INTO vocab_state (only_row, max_segment_id, refreshed_at)
  VALUES (TRUE, 0, NULL) ON CONFLICT DO NOTHING;

-- ---------------------------------------------------------------------------
-- Hybrid cross-script search (hybrid_search.py, hsearch_app.py on :5010)
-- ---------------------------------------------------------------------------
-- Created and owned by their build tools (DDL lives there, not here, so the
-- two cannot drift). None of them changes segments or any transcript.
--
--   search_vocab       one row per distinct archive word (from segments_vocab)
--                      with script, phoneme sequence, coarse keys k1/k2,
--                      keys[] (GIN), trigram (GIN), prefix btrees, and English
--                      capitalization stats (cap_ratio = name, upper_ratio =
--                      acronym).                  tools/build_search_vocab.py
--   asr_confusions     observed ASR form -> expected form, from word-bank
--                      pairs whose wrong form really occurs in the corpus.
--   search_aliases     english_spelling -> correct / observed forms.
--   asr_phoneme_costs  learned phoneme substitution costs.
--                                              tools/build_asr_confusions.py
-- The semantic channel's vectors are files, not tables (Postgres 12 here has
-- no pgvector): Models/semantic_index/, tools/build_semantic_index.py.
