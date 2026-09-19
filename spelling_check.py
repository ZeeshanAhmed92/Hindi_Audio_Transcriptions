"""Which of a term's Close and Distant spellings are the term, and which are other words.

Search resolves a term into every spelling the archive holds that reads like
it, and for a short word that is mostly other words. Measured 2026-09-17 on 15
keywords by labelling sampled chunks: the Close and Distant tabs held 2,395,926
junk chunks against 28,000 real ones — है ("is") under NHAI, सभी ("all") under
SWFI, एल (the letter L) under ola, पॉलिसी ("policy") under police.

Spelling alone cannot separate them, because the same text is both: गस्ट is GST
in "गस्ट काउंसिल की बैठक" and English "gust" elsewhere, पोलिसी is police while
पॉलिसी is policy. What separates them is whether the story is about the term.
So a spelling that is not the term itself has to show that the term is said
near it — within WINDOW_SEC on the same recording, in at least MIN_NEAR of its
chunks and MIN_LIFT times as often as for a random chunk of the same script
(police is in the news everywhere, so "police nearby" alone proves nothing).

Rare names cannot pass that test (a name is said once per story), and do not
need to: a long name that reads alike is not some other word. Neither do the
term's own spellings in other scripts — Telugu మోదీ is मोदी letter for letter.

Measured on this code (Close + Distant, chunk-labelled, 2026-09-17):
  15 keywords rules were tuned on   real kept 83.6%, junk 2,395,926 -> 1,408
  13 keywords never seen in tuning  real kept 97.2%, junk 2,690 -> 1,086 (mostly
                                    the junk share inside mostly-real spellings:
                                    एम्स is AIIMS in 5 chunks of 6)
Every rule is general — no word, letter or language is special-cased. What that
costs: a script-specific letter name the model does not read as the letter
(Marathi व्ही for V in एनडीटीव्ही) is judged by the nearby test like any other
spelling. The Exact tab is not touched here.
"""
import os
import random
import re
import threading
import time

from rapidfuzz import fuzz

import db
import matcher
import suggest
import translit_letters
import tsquery

ENABLED = os.environ.get("SEARCH_SPELLING_CHECK", "1") != "0"
WINDOW_SEC = float(os.environ.get("SEARCH_CHECK_WINDOW_SEC", "120"))
MIN_NEAR = float(os.environ.get("SEARCH_CHECK_MIN_NEAR", "0.05"))
MIN_LIFT = float(os.environ.get("SEARCH_CHECK_MIN_LIFT", "2"))
SAMPLE = int(os.environ.get("SEARCH_CHECK_SAMPLE", "250"))
# A term this many letters long that reads at least CLOSE_READ like a spelling
# is not confused with another word; below it, the nearby test decides.
LONG_LETTERS = 7
CLOSE_READ = 85.0
# A language whose model spelling counts as the term: enough archive that its
# first beam answer is how it writes the word (Maithili's 1,107 segments gave
# गस्त for GST and ओल for ola).
BIG_LANGUAGE_SEGMENTS = 10000
BASE_PER_SCRIPT = 400
BASE_TTL_SEC = 6 * 3600

WORDLISTS = ("/usr/share/dict/american-english", "/usr/share/dict/british-english")
_words = None


def _dictionary():
    """Every word-list entry, lowercased — names included (Bosch, Singh)."""
    global _words
    if _words is None:
        found = set()
        for path in WORDLISTS:
            try:
                with open(path, encoding="utf-8", errors="ignore") as fh:
                    found.update(w.strip().lower() for w in fh if w.strip())
            except OSError:
                pass
        _words = found
    return _words


def fold(s):
    return re.sub(r"[^a-z0-9]", "", (s or "").lower())


# --------------------------------------------------------------------------
# said as letters or as a word
# --------------------------------------------------------------------------

_VOWELS = set("aeiouy")
_DIGRAPHS = ["bh", "ch", "dh", "gh", "jh", "kh", "ph", "sh", "th", "wh", "zh"]
_SINGLE = list("bcdfghjklmnpqrstvwxyz") + _DIGRAPHS
_ONSETS = set([""] + _SINGLE)
_ONSETS |= {a + b for a in _SINGLE for b in ("r", "l", "y", "w", "v")}
_ONSETS |= {"s" + c for c in "cklmnptwvh"} | {
    "sch", "scr", "spl", "spr", "str", "shr", "ksh", "chh", "sph", "squ", "gn", "kn",
    "ps", "ts", "pn", "dhy", "shy", "khy", "thy", "sm", "sn", "dw", "tw", "kw", "gw",
    "sv", "sw", "ny", "hy", "my", "vy", "gy", "ky", "py", "by", "ty", "dy", "ly", "ry",
    "sy", "cz", "dj", "pf", "pt", "scl", "skr", "sk", "phl", "phr", "thr", "chr", "zw",
    "rh", "sq", "q", "mc", "smr", "schw", "schl", "hm", "shm", "shl", "shn", "shw",
    "sht", "tz", "kshm", "ghr", "dhr", "bhr", "stry", "spry"}
_CODAS = {"nch", "nth", "ndh", "nsh", "rth", "rsh", "rch", "ght", "tch", "ksh", "sht",
          "lch", "mph", "lth", "sth", "xth", "dth", "nct", "mpt", "rst", "rld", "rnt",
          "nst", "lpt", "rbs", "ckt", "ngth", "ngst", "ncht", "rdh", "rgh", "ngh", "nkh",
          "ddh", "tth", "cht", "pth", "sch", "lph", "rph", "nts", "mpf", "rtz", "ltz",
          "ntz", "rsch", "tsch", "nsk", "msk", "rck", "nck", "ldt", "rrh", "rrs"}


def _coda_ok(c):
    if c.endswith("s") and len(c) > 1:
        c = c[:-1]
    if len(c) <= 1 or c in _DIGRAPHS:
        return True
    if len(c) == 2:
        return c[1] not in "rlwvj" or c[0] == c[1] or c[0] in "lr"
    return c in _CODAS


def sayable(token):
    """Can this token be SAID as a word (ISRO, BRICS, NASA) rather than only
    spelled out (SWFI, NHAI, BJP)? Biased towards "word": a wrong "word" keeps
    today's behaviour, a wrong "letters" would lose a real word's spellings."""
    s = token.lower()
    if not s.isalpha():
        return True
    runs = []
    for i, ch in enumerate(s):
        vowel = ((ch in _VOWELS and not (ch == "y" and i == 0))
                 or (ch in "wy" and i > 0 and s[i - 1] in "aeiou" and ch != s[i - 1]))
        if runs and runs[-1][1] == vowel:
            runs[-1][0] += ch
        else:
            runs.append([ch, vowel])
    if not any(v for _, v in runs):
        return False
    for j, (run, vowel) in enumerate(runs):
        if vowel:
            continue
        if j == 0:
            if run not in _ONSETS:
                return False
        elif j == len(runs) - 1:
            if not _coda_ok(run):
                return False
        elif not any(_coda_ok(run[:x]) and len(run[:x]) <= 2 and run[x:] in _ONSETS
                     for x in range(len(run) + 1)):
            return False
    return True


def letters_only(term):
    """SWFI, NHAI, BJP, ITR: every token is short, not a dictionary word, and
    cannot be said as a word — so reading it as a word only invents spellings."""
    tokens = (term or "").split()
    words = _dictionary()
    return bool(tokens) and all(
        t.isascii() and t.isalpha() and len(t) <= 6 and t.lower() not in words
        and not sayable(t) for t in tokens)


def term_letters(term):
    if (term or "").isascii():
        return len(re.sub(r"[^A-Za-z]", "", term))
    return len(term.replace(" ", "")) // 2


# --------------------------------------------------------------------------
# the rules that need no archive lookup
# --------------------------------------------------------------------------

_VOICE = str.maketrans({"B": "P", "D": "T", "G": "K", "J": "C", "V": "F", "Z": "S"})


def letters_equal(term, reads):
    """A letter-name reading that IS the acronym once voiced and unvoiced pairs
    are folded — Tamil script has no such split, so ஜிஎஸ்டி reads "GSD" and
    பிஜேபி reads "BJB"."""
    if not (term or "").isascii():
        return False
    want = fold(term).upper().translate(_VOICE)
    return any(r and r.isupper() and fold(r).upper().translate(_VOICE) == want
               for r in (reads or [])[:3])


def initials_equal(term, reads):
    """आरबीआई under "reserve bank of india": a letter reading that is the
    phrase's own initials (translit_letters.initialisms — RBI and RBOI)."""
    tokens = (term or "").split()
    if len(tokens) < 2:
        return False
    return any(letters_equal(ini, reads) for ini in translit_letters.initialisms(tokens))


# A word of a phrase that differs from the term's must still be that word
# misheard: at least this long and this alike. Below it the "spelling" is the
# term with a different word in it — "operation in", "and shipyard", "a power".
REPLACED_MIN_LEN = 4
REPLACED_ALIKE = 55.0


def replaced_word_odd(term, spelling, reads):
    """Does this spelling keep every word of the term, give or take a
    mishearing? Judged on the spelling itself when it is roman, otherwise on
    how it reads. Only for multi-word terms, and only when some reading has
    the same number of words — a split or a join is a different question."""
    want = [fold(w) for w in (term or "").split()]
    if len(want) < 2:
        return False
    candidates = []
    if (spelling or "").isascii():
        candidates.append([fold(w) for w in spelling.split()])
    candidates += [[fold(w) for w in (r or "").split()] for r in (reads or [])[:3]]
    candidates = [c for c in candidates if len(c) == len(want)]
    if not candidates:
        return False
    return not any(
        all(a == b or (len(b) >= REPLACED_MIN_LEN and fuzz.ratio(a, b) >= REPLACED_ALIKE)
            for a, b in zip(want, have))
        for have in candidates)


def other_acronym(term, reads):
    """The spelling reads as a DIFFERENT acronym: SFI or WFI for SWFI, CJP for
    BJP, MOI for modi. A vowel-only difference is the same one (NHAI and NHI
    are one word on air), and a five-letter acronym may lose one letter
    (IRTC for IRCTC)."""
    r0 = (reads or [""])[0] if reads else ""
    # Only a one-word term can be confused with another acronym. A phrase's
    # letters are its initials — आरबीआई under "reserve bank of india" is RBI,
    # which initials_equal recognises; any other letters go to the nearby test.
    if not (r0 and r0.isupper() and (term or "").isascii() and len(term.split()) == 1):
        return False
    have = re.sub(r"[AEIOU]", "", fold(r0).upper())
    want = re.sub(r"[AEIOU]", "", fold(term).upper())
    if have == want:
        return False
    return not (len(fold(term)) >= 5 and len(have) == len(want) - 1
                and any(want[:i] + want[i + 1:] == have for i in range(len(want))))


def swapped(term, reads):
    """The words in the other order: मोटर्स टाटा under "tata motors" is the end
    of one name and the start of the next, not the name."""
    r0 = (reads or [""])[0] if reads else ""
    want = [fold(w) for w in (term or "").split()]
    have = [fold(w) for w in r0.split()]
    if len(want) < 2 or len(have) != len(want) or have == want:
        return False
    alike = lambda xs, ys: all(fuzz.ratio(x, y) >= 75 for x, y in zip(xs, ys))
    return (sorted(have) == sorted(want)
            or (have[0][:3] == want[-1][:3] and have[-1][:3] == want[0][:3])
            or (alike(have, want[::-1]) and not alike(have, want)))


_SCRIPTS = None


def _scripts():
    global _SCRIPTS
    if _SCRIPTS is None:
        from indic_transliteration import sanscript
        _SCRIPTS = {"hindi": sanscript.DEVANAGARI, "marathi": sanscript.DEVANAGARI,
                    "maithili": sanscript.DEVANAGARI, "bengali": sanscript.BENGALI,
                    "gujarati": sanscript.GUJARATI, "punjabi": sanscript.GURMUKHI,
                    "odia": sanscript.ORIYA, "tamil": sanscript.TAMIL,
                    "telugu": sanscript.TELUGU, "kannada": sanscript.KANNADA}
    return _SCRIPTS


def devanagari_key(spelling):
    """The spelling written letter for letter in Devanagari, phonetically folded
    — the same key for मोदी, Telugu మోదీ and Gujarati મોદી."""
    lang = suggest.script_lang(spelling)
    scripts = _scripts()
    if lang not in scripts:
        return None
    try:
        from indic_transliteration import sanscript
        dev = spelling if scripts[lang] == sanscript.DEVANAGARI else \
            sanscript.transliterate(spelling, scripts[lang], sanscript.DEVANAGARI)
    except Exception:
        return None
    return matcher.phon(dev.replace(" ", "")) or None


# --------------------------------------------------------------------------
# said nearby
# --------------------------------------------------------------------------

_base = {"at": 0.0, "rows": {}}
_base_lock = threading.Lock()


def _script_of(text_or_spelling):
    first = (text_or_spelling or "").split()
    return (suggest.script_lang(first[0]) if first else None) or "roman"


def _base_rows():
    """{script: [(id, slot_id, start_sec)]} — random chunks per script, the
    chance rate a term is said near ANY chunk. Built once, then refreshed in
    the background every BASE_TTL_SEC so no search waits for it again."""
    with _base_lock:
        rows, stale = _base["rows"], time.time() - _base["at"] >= BASE_TTL_SEC
        if rows and stale and not _base.get("refreshing"):
            _base["refreshing"] = True
            threading.Thread(target=_refresh_base, daemon=True).start()
        if rows:
            return rows
    return _build_base()


def _refresh_base():
    try:
        with db.reader():
            _build_base()
    except Exception as e:
        print(f"[search] spelling check sample refresh failed: {e}", flush=True)
    finally:
        with _base_lock:
            _base["refreshing"] = False


def _build_base():
    rows = db.query("SELECT id, slot_id, start_sec, text FROM segments TABLESAMPLE SYSTEM (0.5)")
    random.shuffle(rows)
    out = {}
    for r in rows:
        bucket = out.setdefault(_script_of(r["text"]), [])
        if len(bucket) < BASE_PER_SCRIPT:
            bucket.append((r["id"], r["slot_id"], r["start_sec"]))
    # A 0.5% sample holds ~100 Tamil chunks and a handful of Bengali ones, and
    # a chance rate from that few lets other words through (மோசடி, "fraud",
    # under modi). Small languages are topped up from their own recordings.
    for lang, n in suggest.lang_segments().items():
        # Only languages the 0.5% sample under-fills; a big one that files
        # under another script's name (marathi -> Devanagari) is already there.
        if not n or n > 100000 or len(out.get(lang, [])) >= BASE_PER_SCRIPT:
            continue
        extra = db.query(
            "SELECT s.id, s.slot_id, s.start_sec, s.text FROM segments s "
            "JOIN slots sl ON sl.id = s.slot_id WHERE sl.language = %s "
            "AND random() < %s LIMIT %s",
            (lang, min(1.0, BASE_PER_SCRIPT * 3.0 / n), BASE_PER_SCRIPT * 2))
        bucket = out.setdefault(lang, [])
        seen = {i for i, _, _ in bucket}
        for r in extra:
            if len(bucket) >= BASE_PER_SCRIPT:
                break
            if r["id"] not in seen and _script_of(r["text"]) == lang:
                bucket.append((r["id"], r["slot_id"], r["start_sec"]))
    with _base_lock:
        _base["rows"], _base["at"] = out, time.time()
    return out


_NEAR_SQL = """
WITH refs AS MATERIALIZED (
    SELECT r.id, r.slot_id, r.start_sec FROM segments r
    WHERE r.slot_id IN (SELECT DISTINCT slot_id FROM samp)
      AND r.tsv @@ to_tsquery('hindi_fts', %s)),
per AS (
    SELECT s.grp, s.id, bool_or(r.id IS NOT NULL) AS near
    FROM samp s LEFT JOIN refs r
      ON r.slot_id = s.slot_id AND r.id <> s.id
     AND r.start_sec BETWEEN s.start_sec - %s AND s.start_sec + %s
    GROUP BY s.grp, s.id)
SELECT grp, count(*) AS n, count(*) FILTER (WHERE near) AS near FROM per GROUP BY grp
"""


def nearby_rates(spellings, references, exprs=()):
    """{spelling or expr: share of its sampled chunks with a reference said
    within WINDOW_SEC on the same recording}. One statement for all of them.
    `exprs` are ready tsqueries (the loosened NEAR phrases), keyed by
    themselves."""
    ref_q = tsquery.spellings(sorted(references))
    todo = [(v, tsquery.spellings([v])) for v in spellings] + [(e, e) for e in exprs]
    todo = [(v, q) for v, q in todo if q]
    if not ref_q or not todo:
        return {}
    values = ",".join(["(%s,%s)"] * len(todo))
    params = [x for pair in todo for x in pair]
    # The FTS scan is fenced in OFFSET 0: a LATERAL ... LIMIT over the tsvector
    # index otherwise plans as a walk of slots -> segments (minutes).
    sql = f"""
    WITH cand(grp, q) AS (VALUES {values}),
    samp AS MATERIALIZED (
        SELECT c.grp, x.id, x.slot_id, x.start_sec FROM cand c
        CROSS JOIN LATERAL (
            SELECT f.id, f.slot_id, f.start_sec FROM (
                SELECT id, slot_id, start_sec FROM segments
                WHERE tsv @@ to_tsquery('hindi_fts', c.q) OFFSET 0) f
            LIMIT %s) x)
    """ + _NEAR_SQL.replace("WITH refs", ", refs")
    params += [SAMPLE, ref_q, WINDOW_SEC, WINDOW_SEC]
    return {r["grp"]: (r["near"] / r["n"] if r["n"] else 0.0) for r in db.query(sql, params)}


def base_rates(scripts, references):
    """{script: the same share for random chunks of that script}."""
    ref_q = tsquery.spellings(sorted(references))
    base = _base_rows()
    rows = [(s, i, sl, st) for s in scripts for i, sl, st in base.get(s, [])]
    if not ref_q or not rows:
        return {}
    values = ",".join(["(%s,%s,%s,%s)"] * len(rows))
    params = [x for row in rows for x in row]
    sql = (f"WITH samp(grp, id, slot_id, start_sec) AS (VALUES {values})"
           + _NEAR_SQL.replace("WITH refs", ", refs"))
    params += [ref_q, WINDOW_SEC, WINDOW_SEC]
    return {r["grp"]: (r["near"] / r["n"] if r["n"] else 0.0) for r in db.query(sql, params)}


# --------------------------------------------------------------------------
# the decision
# --------------------------------------------------------------------------

def references(term, why, beam_ranks):
    """Spellings that ARE the term: its Exact spellings, each big language's
    first model spelling of it, and the same letters written in another script
    as the main language's Exact spelling."""
    bands = {v: w.get("band") for v, w in why.items() if w.get("band") is not None}
    exact = [v for v, b in bands.items() if b == 0]
    refs = set(exact)
    others = [v for v, b in bands.items() if b != 0]
    if beam_ranks and not letters_only(term):
        segments = suggest.lang_segments()
        first = {v for (lang, v), rank in beam_ranks.items()
                 if rank == 0 and segments.get(lang, 0) >= BIG_LANGUAGE_SEGMENTS}
        refs |= {v for v in others if v in first}
    segments = suggest.lang_segments()
    langs = {suggest.script_lang(v) for v in exact} - {None}
    if langs:
        main = max(langs, key=lambda l: segments.get(l, 0))
        # Same letters AND the same words: राम बोला ("Ram said") is not
        # रामबोला, though the letters are identical once the space is gone.
        keys = {(devanagari_key(v), len(v.split())) for v in exact
                if suggest.script_lang(v) == main}
        refs |= {v for v in others
                 if devanagari_key(v) and (devanagari_key(v), len(v.split())) in keys}
    return refs


def verify(term, why, beam_ranks=None, near_exprs=()):
    """({spelling: reason}, {near_expr, ...}) — the Close and Distant spellings
    to leave out, and the loosened NEAR phrases to leave out.

    An accepted spelling deliberately does NOT vouch for the next one: letting
    them chain recovered 345 chunks of English mis-hearings and let back 1,253
    junk ones (Gujarati પોલિસી, "policy", under police — police stories really
    do talk about policy), so each spelling answers for itself.

    A loosened phrase ("राम" a few words from "बोल") has no reading of its own,
    so it always has to pass the nearby test: under "tata motors" it is
    टाटा ... मोटर्स in a market report, under "rambola" it is "जय श्री राम बोल".

    Never touches the Exact tab. Raises on a database error — the caller
    decides what an unverified search is worth."""
    if not ENABLED:
        return {}, set()
    bands = {v: w.get("band") for v, w in why.items() if w.get("band") is not None}
    exact = {v for v, b in bands.items() if b == 0}
    others = [v for v, b in bands.items() if b != 0]
    near_exprs = [e for e in dict.fromkeys(near_exprs or ()) if e]
    if not others and not near_exprs:
        return {}, set()
    refs = references(term, why, beam_ranks)
    long_term = term_letters(term) >= LONG_LETTERS
    dropped, pending = {}, []
    for v in others:
        w = why[v]
        reads = w.get("reads") or []
        if v in refs or letters_equal(term, reads) or initials_equal(term, reads):
            continue
        if other_acronym(term, reads):
            dropped[v] = "reads as a different acronym"
            continue
        if swapped(term, reads):
            dropped[v] = "the words in the other order"
            continue
        if replaced_word_odd(term, v, reads):
            dropped[v] = "a different word in place of one of the term's"
            continue
        if long_term and (w.get("score") or 0) >= CLOSE_READ:
            continue
        pending.append(v)
    dropped_near = set()
    if pending or near_exprs:
        script_of = {v: _script_of(v) for v in pending}
        script_of.update({e: _script_of(_expr_word(e)) for e in near_exprs})

        def judge(items, vouchers):
            """{item: passed} — is a voucher spelling said near it, more often
            than chance for its script?"""
            if not vouchers or not items:
                return {i: False for i in items}
            spellings = [i for i in items if i in why]
            exprs = [i for i in items if i not in why]
            rates = nearby_rates(spellings, vouchers, exprs)
            bases = base_rates({script_of[i] for i in items}, vouchers)
            out = {}
            for i in items:
                near = rates.get(i, 0.0)
                base = bases.get(script_of[i], 0.0)
                lift = near / base if base else (99.0 if near else 0.0)
                out[i] = near >= MIN_NEAR and lift >= MIN_LIFT
                _last_rate[i] = near
            return out

        passed = judge(pending + near_exprs, refs)
        for v in pending + near_exprs:
            if passed.get(v):
                continue
            if v in why:
                dropped[v] = ("another word: %s is said near it in %d%% of its chunks"
                              % (term, round(_last_rate.get(v, 0.0) * 100)))
            else:
                dropped_near.add(v)
    return dropped, dropped_near


# The last nearby rate measured for a spelling, only so the reason shown on the
# page can quote a number. Not a cache: every verify() measures afresh.
_last_rate = {}


def _expr_word(expr):
    """The first quoted word of a tsquery — which script a NEAR phrase is in."""
    m = re.search(r"'([^']+)'", expr or "")
    return m.group(1) if m else ""
