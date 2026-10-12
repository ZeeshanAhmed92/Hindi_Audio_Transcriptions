#!/usr/bin/env python
"""Build / sync search_vocab: every distinct archive word with its search keys.

One row per WORD, not per occurrence. The keys belong to the word (फडणवीस has
the same phonemes every time it is said), and a row per occurrence would be
~270M rows plus trigram and array indexes -- tens of GB on a disk whose free
space the governor guards with a 20 GiB floor. Where a word occurs is already
answered by segments.tsv's GIN index.

The word list is segments_vocab (a matview over ts_stat that ingest refreshes
every VOCAB_REFRESH_SEC), so these are exactly the lexemes a tsquery can hit.
A sync inserts only the words search_vocab has not seen yet; run it after a
vocab refresh (hybrid_search's service does, on a timer).

  python tools/build_search_vocab.py            # create if needed, then sync
  python tools/build_search_vocab.py --rebuild  # drop and rebuild everything
"""
import argparse
import collections
import io
import os
import re
import sys
import time

import psycopg2

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import phoneme  # noqa: E402
try:
    from metaphone import doublemetaphone   # English spelling rules: pyasi = Piazzi = PS
except ImportError:                          # the table is then left empty, the channel idle
    doublemetaphone = None

DDL = """
CREATE EXTENSION IF NOT EXISTS pg_trgm;
CREATE TABLE IF NOT EXISTS search_vocab (
    term    text PRIMARY KEY,   -- the lexeme exactly as segments.tsv holds it
    script  text NOT NULL,      -- latin / devanagari / telugu / ... / other
    phon    text NOT NULL,      -- phoneme sequence (phoneme.py symbols)
    k1      text NOT NULL,      -- coarse phonetic key
    k2      text NOT NULL,      -- k1 with voicing folded
    keys    text[] NOT NULL     -- {k1, k2}: the plan's phonetic_keys
);
"""
INDEXES = """
CREATE INDEX IF NOT EXISTS search_vocab_k1 ON search_vocab (k1 text_pattern_ops);
CREATE INDEX IF NOT EXISTS search_vocab_k2 ON search_vocab (k2);
CREATE INDEX IF NOT EXISTS search_vocab_keys ON search_vocab USING gin (keys);
CREATE INDEX IF NOT EXISTS search_vocab_term_trgm ON search_vocab USING gin (term gin_trgm_ops);
CREATE INDEX IF NOT EXISTS search_vocab_term_prefix ON search_vocab (term text_pattern_ops);
"""
# Each word's consonant skeleton (phoneme.skeleton). A table of its own, not a
# search_vocab column: adding one rewrites all 3M rows and every index (~1.5 GB
# of churn on a disk the governor holds at a 20 GiB floor); this is ~270 MB,
# written by COPY. One row per word; words with no consonant have no row.
SKELETON_DDL = """
CREATE TABLE IF NOT EXISTS search_vocab_sk (
    term    text NOT NULL,      -- search_vocab.term
    sk      text NOT NULL       -- consonant skeleton: naredco = नरेटको = n-r-t-k
);
"""
SKELETON_INDEX = "CREATE INDEX IF NOT EXISTS search_vocab_sk_sk ON search_vocab_sk (sk)"
# Each English (Latin) word's Double Metaphone codes, one row per code: how an
# English spelling SOUNDS by English rules, which phoneme's letter-by-letter
# reading misses -- "Piazzi" (the ASR's Pyasi) reads "Uusmu", 74% like pyasi,
# while both are PS; coaching / cochin, fadnavis / phadnavis likewise.
METAPHONE_DDL = """
CREATE TABLE IF NOT EXISTS search_vocab_mp (
    term    text NOT NULL,      -- search_vocab.term, Latin script only
    code    text NOT NULL       -- a Double Metaphone code (primary or alternate)
);
"""
METAPHONE_INDEX = "CREATE INDEX IF NOT EXISTS search_vocab_mp_code ON search_vocab_mp (code)"
_LATIN_WORD = re.compile(r"[a-z][a-z']*")


def metaphone_rows(terms):
    """Latin terms -> COPY rows for search_vocab_mp (each distinct code once)."""
    buf = io.StringIO()
    if doublemetaphone is None:
        buf.seek(0)
        return buf
    for t in terms:
        if not t or not _LATIN_WORD.fullmatch(t) or len(t) < 3:
            continue
        for code in dict.fromkeys(c for c in doublemetaphone(t) if c):
            buf.write(f"{t}\t{code}\n")
    buf.seek(0)
    return buf


def metaphones(con, log=print):
    """(Re)fill search_vocab_mp from search_vocab's Latin words -- once, and after
    a metaphone change. sync() keeps it current for new words."""
    t0 = time.time()
    w = con.cursor()
    w.execute(METAPHONE_DDL)
    w.execute("DROP INDEX IF EXISTS search_vocab_mp_code")
    w.execute("TRUNCATE search_vocab_mp")
    rcur = con.cursor("metaphones")
    rcur.itersize = 200_000
    rcur.execute("SELECT term FROM search_vocab WHERE script = 'latin'")
    n = 0
    while True:
        chunk = [r[0] for r in rcur.fetchmany(200_000)]
        if not chunk:
            break
        w.copy_expert("COPY search_vocab_mp (term, code) FROM STDIN", metaphone_rows(chunk))
        n += len(chunk)
    rcur.close()
    w.execute(METAPHONE_INDEX)
    w.execute("ANALYZE search_vocab_mp")
    con.commit()
    log(f"search_vocab_mp: {n:,} Latin words in {time.time() - t0:.0f}s")


def rows_for(terms):
    buf = io.StringIO()
    for t in terms:
        if not t or "\t" in t or "\n" in t or "\\" in t:
            continue
        ph = phoneme.phones(t)
        k1, k2 = phoneme.key1(ph), phoneme.key2(ph)
        keys = "{" + ",".join('"%s"' % k for k in dict.fromkeys((k1, k2)) if k) + "}"
        buf.write(f"{t}\t{phoneme.script_of(t)}\t{ph}\t{k1}\t{k2}\t{keys}\n")
    buf.seek(0)
    return buf


def skeleton_rows(pairs):
    """(term, phon) -> COPY rows for search_vocab_sk."""
    buf = io.StringIO()
    for t, ph in pairs:
        if not t or "\t" in t or "\n" in t or "\\" in t or not ph:
            continue
        sk = phoneme.skeleton(ph)
        if sk:
            buf.write(f"{t}\t{sk}\n")
    buf.seek(0)
    return buf


def skeletons(con, log=print):
    """(Re)fill search_vocab_sk from search_vocab -- once, and after a phoneme.py
    change. sync() keeps it current for new words."""
    t0 = time.time()
    w = con.cursor()
    w.execute(SKELETON_DDL)
    w.execute("DROP INDEX IF EXISTS search_vocab_sk_sk")
    w.execute("TRUNCATE search_vocab_sk")
    rcur = con.cursor("skeletons")
    rcur.itersize = 200_000
    rcur.execute("SELECT term, phon FROM search_vocab")
    n = 0
    while True:
        chunk = rcur.fetchmany(200_000)
        if not chunk:
            break
        w.copy_expert("COPY search_vocab_sk (term, sk) FROM STDIN", skeleton_rows(chunk))
        n += len(chunk)
    rcur.close()
    w.execute(SKELETON_INDEX)
    w.execute("ANALYZE search_vocab_sk")
    con.commit()
    log(f"search_vocab_sk: {n:,} words in {time.time() - t0:.0f}s")


def sync(con, batch=50_000, log=print):
    """Insert the words segments_vocab has and search_vocab does not."""
    t0 = time.time()
    con.cursor().execute(SKELETON_DDL)
    con.cursor().execute(METAPHONE_DDL)
    cur = con.cursor(name="missing_terms")
    cur.itersize = batch
    cur.execute("SELECT v.term FROM segments_vocab v "
                "WHERE NOT EXISTS (SELECT 1 FROM search_vocab s WHERE s.term = v.term)")
    wcur, n = con.cursor(), 0
    while True:
        chunk = [r[0] for r in cur.fetchmany(batch)]
        if not chunk:
            break
        wcur.copy_expert("COPY search_vocab (term, script, phon, k1, k2, keys) FROM STDIN",
                         rows_for(chunk))
        wcur.copy_expert("COPY search_vocab_sk (term, sk) FROM STDIN",
                         skeleton_rows((t, phoneme.phones(t)) for t in chunk))
        wcur.copy_expert("COPY search_vocab_mp (term, code) FROM STDIN", metaphone_rows(chunk))
        n += len(chunk)
        if n % (batch * 10) == 0:
            log(f"  {n:,} words keyed ({time.time()-t0:.0f}s)")
    cur.close()
    con.commit()
    return n, time.time() - t0


_WORD = re.compile(r"[A-Za-z][A-Za-z']*|[.?!]")


def case_stats(con, log=print):
    """How often each English word is written capitalized MID-sentence in the
    English transcripts: names are ("President Donald Trump"), common words are
    not ("the market"). search_vocab.cap_ratio lets the engine tell a name that
    may be searched on its own (Trump) from a word that may not (operation)."""
    t0 = time.time()
    n_all, n_cap, n_up = collections.Counter(), collections.Counter(), collections.Counter()
    cur = con.cursor(name="english_text")
    cur.itersize = 20_000
    cur.execute("SELECT s.text FROM segments s JOIN slots sl ON sl.id = s.slot_id "
                "WHERE sl.language = 'english'")
    rows = 0
    for (text,) in cur:
        rows += 1
        start = True
        for w in _WORD.findall(text or ""):
            if w in ".?!":
                start = True
                continue
            lw = w.lower().strip("'")
            n_all[lw] += 1
            if len(w) >= 2 and w.isupper():
                n_up[lw] += 1               # NHAI, NDTV, GST: an acronym, read as letters
            elif not start and w[0].isupper():
                n_cap[lw] += 1
            start = False
    cur.close()
    log(f"  case stats over {rows:,} English segments, {len(n_all):,} words ({time.time()-t0:.0f}s)")
    w = con.cursor()
    w.execute("ALTER TABLE search_vocab ADD COLUMN IF NOT EXISTS cap_n integer, "
              "ADD COLUMN IF NOT EXISTS cap_ratio real, ADD COLUMN IF NOT EXISTS upper_ratio real")
    w.execute("CREATE TEMP TABLE case_tmp (term text, n integer, r real, u real) ON COMMIT DROP")
    buf = io.StringIO()
    for lw, n in n_all.items():
        if "\t" not in lw and "\\" not in lw:
            buf.write(f"{lw}\t{n}\t{n_cap[lw] / n:.4f}\t{n_up[lw] / n:.4f}\n")
    buf.seek(0)
    w.copy_expert("COPY case_tmp FROM STDIN", buf)
    w.execute("UPDATE search_vocab v SET cap_n = c.n, cap_ratio = c.r, upper_ratio = c.u "
              "FROM case_tmp c WHERE c.term = v.term")
    con.commit()


def rekey(con, log=print):
    """Recompute keys after a phoneme.py change; rewrite only the rows that moved.

    The table stays live throughout (no drop), so the search service keeps
    answering; restart it afterwards so its in-memory key lists reload."""
    t0 = time.time()
    rcur = con.cursor("rekey")
    rcur.itersize = 100_000
    rcur.execute("SELECT term, phon FROM search_vocab")
    changed = [t for t, ph in rcur if phoneme.phones(t) != ph]
    rcur.close()
    if changed:
        w = con.cursor()
        w.execute("CREATE TEMP TABLE rekey_tmp (term text, script text, phon text, k1 text, k2 text, "
                  "keys text[]) ON COMMIT DROP")
        w.copy_expert("COPY rekey_tmp FROM STDIN", rows_for(changed))
        w.execute("UPDATE search_vocab v SET phon = t.phon, k1 = t.k1, k2 = t.k2, keys = t.keys "
                  "FROM rekey_tmp t WHERE v.term = t.term")
    con.commit()
    log(f"rekeyed {len(changed):,} words in {time.time() - t0:.0f}s")
    skeletons(con, log=log)
    return changed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rebuild", action="store_true")
    ap.add_argument("--rekey", action="store_true", help="recompute keys after a phoneme.py change")
    ap.add_argument("--case-stats", action="store_true", help="(re)compute English capitalization stats")
    ap.add_argument("--skeletons", action="store_true", help="(re)fill search_vocab_sk from search_vocab")
    ap.add_argument("--metaphones", action="store_true", help="(re)fill search_vocab_mp from search_vocab")
    a = ap.parse_args()
    con = psycopg2.connect(os.environ["PG_DSN"])
    cur = con.cursor()
    if a.rekey:
        changed = rekey(con)
        print("examples:", ", ".join(changed[:25]))
        return
    if a.skeletons:
        skeletons(con)
        return
    if a.metaphones:
        metaphones(con)
        return
    if a.rebuild:
        cur.execute("DROP TABLE IF EXISTS search_vocab")
        cur.execute("DROP TABLE IF EXISTS search_vocab_sk")
        cur.execute("DROP TABLE IF EXISTS search_vocab_mp")
    cur.execute(DDL)
    con.commit()
    n, secs = sync(con)
    print(f"synced {n:,} new words in {secs:.0f}s")
    cur.execute("SELECT count(*) FROM information_schema.columns "
                "WHERE table_name = 'search_vocab' AND column_name = 'cap_ratio'")
    if a.case_stats or a.rebuild or not cur.fetchone()[0]:
        case_stats(con)
    cur.execute("SELECT EXISTS (SELECT 1 FROM search_vocab_sk LIMIT 1)")
    if a.rebuild or not cur.fetchone()[0]:
        skeletons(con)
    cur.execute(METAPHONE_DDL)
    cur.execute("SELECT EXISTS (SELECT 1 FROM search_vocab_mp LIMIT 1)")
    if a.rebuild or not cur.fetchone()[0]:
        metaphones(con)
    t0 = time.time()
    cur.execute(INDEXES)
    cur.execute("ANALYZE search_vocab")
    con.commit()
    cur.execute("SELECT count(*), pg_size_pretty(pg_total_relation_size('search_vocab')) FROM search_vocab")
    print("search_vocab: %s rows, %s (indexes %.0fs)" % (*cur.fetchone(), time.time() - t0))


if __name__ == "__main__":
    main()
