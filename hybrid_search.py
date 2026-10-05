"""Multistage cross-script search: understand -> parallel retrieval -> rerank.

    English query
       -> query understanding   exact form, controlled spelling variants,
                                phoneme readings, transliterations, translations,
                                curated aliases (search_aliases)
       -> candidate WORDS       exact | trigram spelling | phonetic key |
                                phonetic key2 | phonetic prefix (inflection) |
                                phonetic near (edit distance on keys) |
                                learned ASR confusions (asr_confusions)
       -> candidate SEGMENTS    phrase | all words | partial -- OR across
                                channels, never one strict AND
       -> weighted rerank       exact / spelling / phoneme / context / semantic
       -> bands                 exact > close > partial > distant: a weak
                                variant never outranks an exact match

Transcripts are never modified or romanized. Every key lives in search_vocab
(one row per distinct archive word, tools/build_search_vocab.py); where a word
occurs is answered by segments.tsv's existing GIN index, and word positions for
phrase scoring come from the same tsvector, so the rerank reads exactly the
words the index matched.

Failures are LOUD: if transliteration or translation is unavailable the answer
carries a warning and is not cached. Measured 2026-09-23: with the GPU loaded
the live search silently lost its translations (earthquake 305 -> 65 results)
and cached the thin answer.
"""
import collections
import itertools
import json
import os
import re
import threading
import time
import types
import unicodedata
from concurrent.futures import ThreadPoolExecutor

import psycopg2
import psycopg2.extras
import psycopg2.pool
import requests
from rapidfuzz import fuzz
from rapidfuzz import process as rf_process
from rapidfuzz.distance import Levenshtein

import math

import phoneme
import synonyms
import translit_letters

TRANSLIT_URL = os.environ.get("TRANSLIT_SERVICE_URL", "http://127.0.0.1:5004").rstrip("/")
TRANSLATE_URL = os.environ.get("TRANSLATE_SERVICE_URL", "http://127.0.0.1:5008").rstrip("/")
SERVICE_TIMEOUT = float(os.environ.get("HSEARCH_SERVICE_TIMEOUT", "25"))
TRANSLIT_TOPK = int(os.environ.get("HSEARCH_TRANSLIT_TOPK", "5"))
# Operator decisions, 2026-09-23. This is a WORD search: the term, its
# spellings and sound in any language -- never related meaning.
#   translation ON   the term in each language (शेयर बाजार, భూకంపం): measured
#                    mAP 0.768 -> 0.929 on the 7-language pool
#   synonyms OFF     other words for similar things; measured 0.929 -> 0.921
#                    (stock market 0.85 -> 0.76) and slower
#   acronyms as typed -- no letter names or spoken word (rk -> "aar ke",
#                    MRAI -> "maai")
#   word bank OFF    no aliases, learned garbles or learned sound costs from it
#   meaning (semantic) search OFF
USE_TRANSLATE = os.environ.get("HSEARCH_TRANSLATE", "1") == "1"
USE_SYNONYMS = os.environ.get("HSEARCH_SYNONYMS", "0") == "1"
EXPAND_ACRONYMS = os.environ.get("HSEARCH_ACRONYM_EXPAND", "0") == "1"
USE_WORDBANK = os.environ.get("HSEARCH_WORDBANK", "0") == "1"
USE_SEMANTIC = os.environ.get("HSEARCH_SEMANTIC", "0") == "1"

# The plan's reranking weights.
WEIGHTS = {"exact": 0.35, "spelling": 0.20, "phoneme": 0.25, "context": 0.10, "semantic": 0.10}
BANDS = ("exact", "close", "partial", "related", "distant")
SEM_K = int(os.environ.get("HSEARCH_SEM_K", "500"))
# bge-m3 cosines are compressed: measured, the real finds sit at 0.40-0.50
# (stock market: 186/377 real at >= 0.45, nothing above 0.5).
SEM_MIN = float(os.environ.get("HSEARCH_SEM_MIN", "0.45"))

WORDS_PER_SLOT = int(os.environ.get("HSEARCH_WORDS_PER_SLOT", "150"))      # sound/spelling matches
VETTED_PER_SLOT = int(os.environ.get("HSEARCH_VETTED_PER_SLOT", "400"))    # known spellings + inflections
PHONETIC_ROWS = int(os.environ.get("HSEARCH_PHONETIC_ROWS", "20000"))
DP_CANDIDATES = int(os.environ.get("HSEARCH_DP_CANDIDATES", "1500"))
# The newest N segments a plan scores. 30000 (user, 2026-09-27: 50000 took 11-15 s
# on boolean searches once the full archive was back behind the 14-day search
# floor; was 8000, which cut "modi" to its last 4 days of 59,624 matches).
CAP = {"phrase": 30000, "all": 30000, "partial": 2500, "single": 30000}
# Scoring is pure Python on one core: 8.9 of 11.4 s for "modi" at 60k segments.
# A pool of SCORE_WORKERS processes splits it, results identical (all 25 searches).
# Only a set of SCORE_POOL_MIN_ROWS or more goes to the pool; below that it costs
# more than it saves. 8 workers: 12 were no faster, 4 slower.
SCORE_WORKERS = int(os.environ.get("HSEARCH_SCORE_WORKERS", "8"))
SCORE_POOL_MIN_ROWS = 3000
SCORE_POOL_TIMEOUT = 120
# A slot may retrieve on its own ("Trump" said without "Donald") only if its
# words are not everyday vocabulary: at most this share of all segments.
PARTIAL_MAX_SHARE = float(os.environ.get("HSEARCH_PARTIAL_MAX_SHARE", "0.02"))
ATTESTED_SPELL = float(os.environ.get("HSEARCH_ATTESTED_SPELL", "0.75"))
ARCHIVE_LANG_SHARE = float(os.environ.get("HSEARCH_ARCHIVE_LANG_SHARE", "0.002"))
# English transcripts capitalize names mid-sentence and not common words:
# trump 0.87, gandhi 0.95, sindoor 0.95 vs market 0.03, flood 0.006, operation 0.33.
NAME_CAP_RATIO = float(os.environ.get("HSEARCH_NAME_CAP_RATIO", "0.6"))
ACRONYM_UPPER_RATIO = float(os.environ.get("HSEARCH_ACRONYM_UPPER_RATIO", "0.5"))
# English endings a Latin word may carry and still be the same word (floods,
# flooded, flooding). An arbitrary suffix makes another word: shah -> shahrukh.
LATIN_SUFFIXES = ("s", "es", "'s", "d", "ed", "ing", "ings", "er", "ers")
# An Indic stem shorter than this is a syllable, not a word: शाह + ी is शाही
# ("royal"), सीस + ी is सीसी (memory: MIN_INFLECT_LEN, same cliff).
MIN_INFLECT_STEM = 4
# Letter names sound alike, so for an acronym near-sound is weak evidence: one
# letter off is another organisation (NHM, NSI for NHAI). Garbles of the right
# letters differ in a vowel and score ~0.97 (एनएचईआई).
ACRONYM_PHON = 0.95
# Context (pseudo-relevance feedback): Partial / Close results must share the
# vocabulary of the Exact results -- Trump comes with अमेरिका, राष्ट्रपति, टैरिफ;
# "puram" alone in a Thiruvananthapuram story does not.
CTX_PROFILE_SIZE = 300
CTX_MIN_EXACT = 5
# Space variants: the archive writes a name joined AND split (चंद्रप्रकाश 19,
# चंद्र प्रकाश 45 segments), and each typed form found only its own half.
# A name's translation must still sound like the name (see _name_translation_ok)
NAME_TRANSLATION_SOUND = float(os.environ.get("HSEARCH_NAME_TRANSLATION_SOUND", "0.6"))
NAME_TRANSLATION_COVER = 0.6            # ...and cover most of it: రాహుల్ is not "rahulgandhi"
SPLIT_CLOSE_JOINED = 0.95               # a split's Close row, words read together ~ the typed word
SPLIT_MIN_LEN = 7          # letters, before a single word is tried split (somnath, ramnath)
SPLIT_MIN_DOC = int(os.environ.get("HSEARCH_SPLIT_MIN_DOC", "300"))   # each half a common word (Indic, by sound)
SPLIT_LATIN_DOC = int(os.environ.get("HSEARCH_SPLIT_LATIN_DOC", "20"))  # ...and written in the English transcripts
PHRASE_GAP = 3                       # "राहुल जी गांधी": up to 2 words between

STOP = {"of", "the", "and", "in", "on", "for", "to", "a", "an", "at", "by",
        "ka", "ki", "ke", "se", "me", "mein", "aur", "ko"}
LETTER_NAMES = {"a": "e", "b": "bee", "c": "see", "d": "dee", "e": "ee", "f": "ef",
                "g": "jee", "h": "ech", "i": "aai", "j": "je", "k": "ke", "l": "el",
                "m": "em", "n": "en", "o": "o", "p": "pee", "q": "kyu", "r": "aar",
                "s": "es", "t": "tee", "u": "yu", "v": "vee", "w": "dablyu",
                "x": "eks", "y": "vaai", "z": "zed"}
_ORD = "ORDER BY sv.doc DESC NULLS LAST, v.term "     # deterministic candidate order (see slot_words)
_TOKEN = re.compile(r"[\wऀ-෿‌‍]+")
_TSV = re.compile(r"'((?:[^']|'')+)':([0-9A-D,]+)")


def _lex(w):
    return "'" + w.replace("'", "''") + "'"


def _or(parts):
    parts = [p for p in dict.fromkeys(parts) if p]
    return "" if not parts else parts[0] if len(parts) == 1 else "(" + " | ".join(parts) + ")"


# -- abbreviations -------------------------------------------------------------------
# An abbreviation typed as the whole query (MRAI, NHAI, RK, M R A I, M.R.A.I., gst)
# is searched as its LETTERS, in order and touching, in every script: the ASR writes
# a spoken abbreviation as letter names, spaced (एम आर ए आई), joined (एनएचएआई) or
# part-joined, and the English channels as MRAI / M.R.A.I. MRI (एम आर आई) and
# MRAP (एम आर ए पी) are other abbreviations, not near misses of MRAI.
# Measured 2026-09-24: typed MRAI found 0 (matched as typed only); "M R A I" made
# the letters separate words with "a" optional, so MRI and MRAP were Exact and the
# real एम आर ए आई was Distant "[words apart]".
ACRONYM_MAX = 6
# Partial (user, 2026-09-27: "IRDAI came in ET Now as IRDA"): the letters with ONE
# dropped from either end, at least this many left -- IRDAI -> IRDA, RDAI; HFCL ->
# HFC, FCL; nothing for GST or BJP. Measured over 14 days: IRDA +183, all the
# regulator; but a shorter run is often another name -- HFC is "HFC Bank" (HDFC
# misheard), BMC for BMCL is Mumbai's corporation, UPS for UPSC. Kept anyway
# (user's choice over "only when the full one is said nearby", which lost half of
# IRDA: ETNowSwadesh says आई आर डी ए and hardly ever IRDAI).
ACRONYM_PARTIAL_MIN = 3
# Who a Partial row is about (label_partials): a word in more than this share of
# all segments is an ordinary word (और, के, the, मंत्री, Mr), never part of a
# name; a matched word scoring under WHO_SPELLING is only a sound-alike (जोश).
WHO_COMMON_SHARE = 0.005
WHO_SPELLING = 0.9
WHO_LETTER_WORD_DOC = 300000     # a letter name more common than this is a word too (जी, के)
# Letter names per SCRIPT. Devanagari/Kannada/Tamil/Telugu are the hand-checked
# tables in translit_letters; Gujarati and Gurmukhi are the Devanagari names moved
# letter for letter (the Unicode blocks are parallel). The translit service's own
# tables for those languages are not used: its Marathi table names A "आय" and I
# "एआय", which would read one abbreviation as another.
_ACR_SCRIPTS = {"hindi": "devanagari", "marathi": "devanagari", "gujarati": "gujarati",
                "punjabi": "gurmukhi", "kannada": "kannada", "tamil": "tamil", "telugu": "telugu"}
_ACR_FROM_DEVANAGARI = {"gujarati": 0x0A80, "gurmukhi": 0x0A00}
_ACR_EXTRA = {"devanagari": {"i": ["आय"], "y": ["वाय"]}}      # Marathi spellings of I, Y
_ACR_SEP = r"[\s.\-/'’]*"


def _from_devanagari(word, base):
    out = []
    for ch in word:
        o = ord(ch)
        if 0x0900 <= o <= 0x097F:
            c = chr(base + o - 0x0900)
            if unicodedata.name(c, None) is None:
                return None
            ch = c
        out.append(ch)
    return "".join(out)


def _acronym_table(script):
    """{letter: [name, ...]} for one script, or None."""
    base = translit_letters.LETTER_NAMES
    if script == "devanagari":
        t = {k: list(v) for k, v in base["hindi"].items()}
    elif script in _ACR_FROM_DEVANAGARI:
        t = {}
        for k, v in base["hindi"].items():
            conv = [c for c in (_from_devanagari(x, _ACR_FROM_DEVANAGARI[script]) for x in v) if c]
            if conv:
                t[k] = conv
    elif script in base:
        t = {k: list(v) for k, v in base[script].items()}
    else:
        return None
    for k, v in _ACR_EXTRA.get(script, {}).items():
        t[k] = list(dict.fromkeys(t.get(k, []) + v))
    return t


def _groupings(n):
    """Every split of n letters into consecutive runs: spaced, joined and between."""
    for mask in range(1 << (n - 1)):
        cuts, start = [], 0
        for i in range(1, n):
            if mask >> (i - 1) & 1:
                cuts.append((start, i))
                start = i
        cuts.append((start, n))
        yield cuts


def _acronym_shorter(letters):
    """The Partial runs of an abbreviation: one letter off either end."""
    if len(letters) - 1 < ACRONYM_PARTIAL_MIN:
        return []
    return list(dict.fromkeys([letters[:-1], letters[1:]]))


def _word_edge(text, a, b):
    """True if text[a:b] is not glued to a letter, mark or digit on either side."""
    def glued(ch):
        return unicodedata.category(ch)[0] in "LMN"
    return not (a > 0 and glued(text[a - 1])) and not (b < len(text) and glued(text[b]))


_LAST_WORD = re.compile(r"[\wऀ-෿‌‍]+$")
_FIRST_WORD = re.compile(r"^[\wऀ-෿‌‍]+")


def _neighbours(text, a, b):
    """The words either side of text[a:b], past spaces and dots."""
    left = _LAST_WORD.search(text[:a].rstrip(" .-/'’"))
    right = _FIRST_WORD.search(text[b:].lstrip(" .-/'’"))
    return (left.group(0) if left else "", right.group(0) if right else "")


# -- abbreviation full forms ------------------------------------------------------------
# The user's approved list (search_lists/abbreviations.json, built from the Yes rows of
# their sheet by tools/build_abbreviations.py; a search-only list, never the word bank):
# an abbreviation in the query also searches its full forms -- CM finds मुख्यमंत्री,
# चीफ मिनिस्टर, chief minister and the other languages' translations -- for EVERY
# meaning the list gives it (user, 2026-10-04: "if abbreviations stands for multiple
# forms then it is correct"). Only the forms the sheet showed and counted: never the
# abbreviation translated (MP -> सांसद only, AAP -> AIADMK). A full form is the term
# itself, so it ranks like a translation: Exact when typed alone; beside other words
# ("cm yogi") it must sit next to them, like any phrase. Rows marked "Both ways" also
# work in reverse: the full form (two words or more) typed as the whole query finds the
# abbreviation's letters. One way where the abbreviation has another meaning (CM = centimeter) or is
# a word (IT, US) -- and "in" typed in lower case is the word, never Indian Navy.
USE_FULL_FORMS = os.environ.get("HSEARCH_FULL_FORMS", "1") == "1"
FULL_FORMS_PATH = os.environ.get("HSEARCH_FULL_FORMS_PATH") or os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "search_lists", "abbreviations.json")
FULL_FORM_MAX_TOKENS = 3            # the longest abbreviation, in words: Dy. Speaker, Maj Gen
FULL_FORMS_RECHECK_SEC = 5


class _LazyPositions(dict):
    """{lexeme: [positions]} from a tsvector's text, each list parsed on first
    use: a row has ~100 lexemes and a match looks at two or three of them."""

    def __init__(self, pairs):
        super().__init__((lex.replace("''", "'"), p) for lex, p in pairs)

    def __getitem__(self, w):
        v = dict.__getitem__(self, w)
        if isinstance(v, str):
            v = [int(x.rstrip("ABCD")) for x in v.split(",")]
            dict.__setitem__(self, w, v)
        return v

    def get(self, w, default=None):
        return self[w] if w in self else default


class FullForms:
    """The list in memory, reloaded when its file changes."""

    def __init__(self, path):
        self.path, self.mtime, self.checked, self.n = path, None, 0.0, 0
        self.by_abbr, self.by_form = {}, {}
        self.lock = threading.Lock()

    def get(self):
        now = time.time()
        if now - self.checked >= FULL_FORMS_RECHECK_SEC:
            self.checked = now
            try:
                mtime = os.path.getmtime(self.path)
            except OSError:
                mtime = None
            if mtime != self.mtime:
                with self.lock:
                    if mtime != self.mtime:
                        self._load(mtime)
        return self.by_abbr, self.by_form

    @staticmethod
    def key(text):
        return tuple(t.lower() if t.isascii() else t for t in _TOKEN.findall(unicodedata.normalize("NFC", text or "")))

    def _load(self, mtime):
        by_abbr, by_form, n = collections.defaultdict(list), collections.defaultdict(list), 0
        if mtime is not None:
            try:
                with open(self.path, encoding="utf-8") as fh:
                    data = json.load(fh)
            except Exception as e:           # keep the list already loaded; retried on the next change
                print(f"full forms: cannot read {self.path}: {e!r}", flush=True)
                return
            for e in data.get("entries", []):
                forms = [{"kind": f["kind"], "lang": f["lang"], "text": f["text"],
                          "groups": [tuple(g) for g in f["words"]]}
                         for f in e.get("forms", []) if f.get("words") and all(f["words"])]
                key = self.key(e.get("abbr"))
                if not forms or not key:
                    continue
                phrases = [" <-> ".join(_or([_lex(w) for w in g]) for g in f["groups"]) for f in forms]
                entry = {"abbr": e["abbr"], "full": e["full"], "both_ways": bool(e.get("both_ways")),
                         "forms": forms, "expr": _or(["(" + p + ")" for p in phrases])}
                n += 1
                by_abbr[key].append(entry)
                if len(key) > 1 and all(len(t) == 1 for t in key):
                    by_abbr[("".join(key),)].append(entry)          # A&N typed as AN
                if entry["both_ways"]:
                    # Two words or more: "junior" or मुख्यालय typed alone is the
                    # word, and its letters (J R) are mostly someone's initials.
                    for f in forms:
                        fk = tuple(g[0] for g in f["groups"])
                        if len(fk) >= 2 and entry not in by_form[fk]:
                            by_form[fk].append(entry)
        self.by_abbr, self.by_form, self.n, self.mtime = dict(by_abbr), dict(by_form), n, mtime
        print(f"full forms: {n} loaded from {self.path}", flush=True)

    @staticmethod
    def in_tsv(tsv, forms):
        """(entry, form, words) of the first full form whose every word is in the
        segment; cheap, for highlighting rows the tsquery already matched."""
        for e, f in forms:
            got = []
            for g in f["groups"]:
                w = next((w for w in g if "'" + w.replace("'", "''") + "':" in tsv), None)
                if w is None:
                    break
                got.append(w)
            else:
                return e, f, got
        return None

    @staticmethod
    def spans(pos, forms):
        """Every place a full form is said: (entry, form, words, first, last position)."""
        out = []
        for e, f in forms:
            g0 = f["groups"][0]
            for p in sorted({p for w in g0 for p in pos.get(w, ())}):
                got = []
                for k, g in enumerate(f["groups"]):
                    w = next((w for w in g if p + k in pos.get(w, ())), None)
                    if w is None:
                        break
                    got.append(w)
                else:
                    out.append((e, f, got, p, p + len(got) - 1))
        return out


def phon_threshold(ph):
    """Adaptive acceptance: short readings must match almost exactly (plan:
    'a 50% match means something different for 5 characters and 20')."""
    w = phoneme.weight(ph)
    return 0.92 if w <= 3 else 0.84 if w <= 5 else 0.78 if w <= 8 else 0.72


def trgm_threshold(tok):
    n = len(tok)
    return 1.0 if n <= 3 else 0.6 if n <= 6 else 0.5


def near_budget(k):
    n = len(k)
    return 0 if n <= 3 else 1 if n <= 6 else 2


class Slot:
    """One query token and everything understanding produced for it."""

    def __init__(self, token, latin, optional=False):
        self.token, self.latin, self.optional = token, latin, optional
        self.readings = []            # (phon, conf, kind, source form)
        self.forms = {}               # exact spelling -> (conf, kind)
        self.words = {}               # accepted corpus word -> info
        self.attested = {}            # script -> known forms the corpus holds
        self.name_like = not latin    # set from English capitalization in understand()
        self.corrected = None         # "did you mean" spelling, when one was used
        self.acronym = False          # written ALL CAPS in English transcripts (NHAI, NDTV)
        self.typed_acronym = False    # typed in capitals / without a vowel
        self.sound_only = False       # an alternative spacing: no translation, no did-you-mean

    def add_form(self, form, conf, kind):
        form = form.lower() if phoneme.script_of(form) == "latin" else form
        if form and (form not in self.forms or self.forms[form][0] < conf):
            self.forms[form] = (conf, kind)
        ph = phoneme.phones(form)
        if ph and not any(r[0] == ph for r in self.readings):
            self.readings.append((ph, conf, kind, form))


# The scoring pool. Only the search service starts it (start_score_pool), so
# nothing else that imports this module starts processes. Spawned, not forked:
# the engine holds a DB connection pool and threads, and a forked child can
# inherit a lock some other thread was holding.
_score_pool = None
_score_pool_on = False
_score_pool_lock = threading.Lock()


def start_score_pool():
    global _score_pool_on
    _score_pool_on = SCORE_WORKERS > 1
    _get_score_pool()


def _get_score_pool():
    global _score_pool
    with _score_pool_lock:
        if _score_pool is None and _score_pool_on:
            import multiprocessing
            _score_pool = multiprocessing.get_context("spawn").Pool(SCORE_WORKERS)
        return _score_pool


def _drop_score_pool():
    global _score_pool
    with _score_pool_lock:
        if _score_pool is not None:
            _score_pool.terminate()
            _score_pool = None


def _score_chunk(args):
    """One worker's share: (result, the segment's lexemes) per row, in order."""
    items, req = args
    out = []
    for r, lvl in items:
        pos = Engine._positions(r[2])
        out.append((Engine._score_segment(r, lvl, req, pos), list(pos)))
    return out


class Engine:
    def __init__(self, dsn=None, minconn=2, maxconn=24):
        self.pool = psycopg2.pool.ThreadedConnectionPool(minconn, maxconn, dsn or os.environ["PG_DSN"])
        self._svc_cache, self._lock = {}, threading.Lock()
        with self.conn() as con:
            cur = con.cursor()
            if USE_WORDBANK:                 # costs learned from word-bank pairs
                cur.execute("SELECT a, b, cost FROM asr_phoneme_costs")
                phoneme.learn({(a, b): c for a, b, c in cur.fetchall()})
            cur.execute("SELECT count(*) FROM segments")
            self.n_segments = cur.fetchone()[0]
            cur.execute("SELECT sl.language, count(*) FROM segments s JOIN slots sl ON sl.id = s.slot_id GROUP BY 1")
            self.lang_segments = {l: n for l, n in cur.fetchall() if l}
        self.reload_keys()
        self.full_forms = FullForms(FULL_FORMS_PATH)
        if USE_FULL_FORMS:
            self.full_forms.get()
        self.sem = None
        if USE_SEMANTIC:            # off (user: no meaning search); loaded only if switched on
            try:
                import semantic_index
                self.sem = semantic_index.SemanticIndex.load()
            except Exception as e:          # the lexical/phonetic engine works without it
                self.sem_error = str(e)

    # -- infrastructure -------------------------------------------------------
    class _Con:
        def __init__(self, pool):
            self.pool = pool

        def __enter__(self):
            self.con = self.pool.getconn()
            self.con.set_session(readonly=True, autocommit=True)
            return self.con

        def __exit__(self, *exc):
            self.pool.putconn(self.con)

    def conn(self):
        return Engine._Con(self.pool)

    def reload_keys(self):
        """Distinct coarse keys in memory for the edit-distance channel."""
        t = time.time()
        with self.conn() as con:
            cur = con.cursor()
            cur.execute("SELECT DISTINCT k1 FROM search_vocab WHERE length(k1) >= 3")
            self.k1_list = [r[0] for r in cur.fetchall()]
            # How common each sound key is in the Indic archive: decides whether
            # both halves of a split ("chandra" + "prakash") are real words.
            cur.execute("SELECT v.k1, max(sv.doc) FROM search_vocab v JOIN segments_vocab sv ON sv.term = v.term "
                        "WHERE v.script <> 'latin' AND length(v.k1) >= 2 GROUP BY v.k1")
            self.k1_doc = dict(cur.fetchall())
            # Name parts the English transcripts write, CAPITALIZED: a split is
            # only real when both halves are ("Chandra"+"Prakash", "Som"+"Nath"),
            # not fragments whose sound key happens to match ("chandr"+"aprakash")
            # and not ordinary words ("pas"+"sport" found पास सपोर्ट, "luck"+"now").
            cur.execute("SELECT v.term FROM search_vocab v JOIN segments_vocab sv ON sv.term = v.term "
                        "WHERE v.script = 'latin' AND sv.doc >= %s AND v.cap_n >= 5 AND v.cap_ratio >= %s",
                        (SPLIT_LATIN_DOC, NAME_CAP_RATIO))
            self.latin_names = {r[0] for r in cur.fetchall()}
        self.keys_loaded = time.time() - t

    def archive_languages(self):
        """Languages holding at least ARCHIVE_LANG_SHARE of the segments. A
        translation into a language the archive barely has is how 'ola' became
        Bodo अला and matched 260 Hindi segments (memory); here बाना/हाड़ for
        "flood" came the same way."""
        return sorted(l for l, n in self.lang_segments.items()
                      if n >= ARCHIVE_LANG_SHARE * self.n_segments)

    def translit_languages(self):
        return [l for l in self.archive_languages() if l != "english"]

    def _service(self, kind, word):
        key = (kind, word)
        with self._lock:
            if key in self._svc_cache:
                return self._svc_cache[key], None
        try:
            if kind == "translit":
                r = requests.get(f"{TRANSLIT_URL}/transliterate", timeout=SERVICE_TIMEOUT,
                                 params={"word": word, "topk": TRANSLIT_TOPK,
                                         "langs": ",".join(self.translit_languages())})
            else:
                r = requests.get(f"{TRANSLATE_URL}/translate", params={"word": word},
                                 timeout=SERVICE_TIMEOUT)
            r.raise_for_status()
            data = r.json() or {}
        except Exception as e:                       # loud, and never cached
            return {}, f"{'transliteration' if kind == 'translit' else 'translation'} unavailable: {str(e)[:120]}"
        if not data:
            return {}, f"{kind} returned nothing"
        with self._lock:
            self._svc_cache[key] = data
        return data, None

    # -- 1. query understanding ------------------------------------------------
    def understand(self, query, sound_only=False):
        q = unicodedata.normalize("NFC", query or "").strip()
        raw_tokens = _TOKEN.findall(q)
        latin_q = all(phoneme.script_of(t) in ("latin", "other") for t in raw_tokens)
        slots = []
        for t in raw_tokens:
            is_latin = phoneme.script_of(t) == "latin"
            tok = t.lower() if is_latin else t
            s = Slot(tok, is_latin, optional=(tok in STOP and len(raw_tokens) > 1))
            s.sound_only = sound_only
            # Typed in capitals (MRAI, RK) or no vowel at all (gst): an acronym,
            # whatever the English transcripts say -- MRAI is too rare there to
            # have statistics, and was read as the word मरई.
            s.typed_acronym = is_latin and len(t) >= 2 and (t.isupper() or not re.search(r"[aeiouy]", tok))
            s.add_form(tok, 1.0, "exact")
            for r in phoneme.readings(tok)[1:]:
                s.readings.append((r, 0.97, "reading", tok))
            if EXPAND_ACRONYMS and is_latin and 2 <= len(tok) <= 6 and (t.isupper() or not re.search(r"[aeiou]", tok)):
                letters = "".join(LETTER_NAMES.get(c, "") for c in tok)
                s.readings.append((phoneme.phones(letters), 0.95, "letters", tok.upper()))
            slots.append(s)
        phrases, warnings = [], []
        if not slots:
            return slots, phrases, warnings
        if latin_q:
            with self.conn() as con:
                cur = con.cursor()
                aliases = []
                if USE_WORDBANK:             # english_spelling -> word-bank forms
                    cur.execute("SELECT form, kind FROM search_aliases WHERE alias = %s",
                                (" ".join(s.token for s in slots),))
                    aliases = cur.fetchall()
                cur.execute("SELECT term, cap_n, cap_ratio, upper_ratio FROM search_vocab WHERE term = ANY(%s)",
                            ([s.token for s in slots],))
                case = {t: (n or 0, r or 0.0, u or 0.0) for t, n, r, u in cur.fetchall()}
            for s in slots:
                n, r, u = case.get(s.token, (0, 0.0, 0.0))
                # a word the English channels never wrote is most likely a name
                s.name_like = r >= NAME_CAP_RATIO if n >= 5 else True
                s.acronym = s.typed_acronym or (n >= 5 and u >= ACRONYM_UPPER_RATIO) \
                    or any(x[2] == "letters" for x in s.readings)
            # A query holding an abbreviation is never translated (below), so it
            # does not wait for the translator either: the service is serial,
            # and "cm fadnavis" queued behind its own discarded translation.
            with ThreadPoolExecutor(2) as ex:
                ft = ex.submit(self._service, "translit", " ".join(s.token for s in slots))
                fl = ex.submit(self._service, "translate", " ".join(s.token for s in slots)) \
                    if USE_TRANSLATE and not sound_only and not any(s.acronym for s in slots) else None
                translit, w1 = ft.result()
                translation, w2 = fl.result() if fl else ({}, None)
            warnings += [w for w in (w1, w2) if w]
            for s in slots:
                if EXPAND_ACRONYMS and s.acronym and not any(x[2] == "letters" for x in s.readings):
                    letters = "".join(LETTER_NAMES.get(c, "") for c in s.token)
                    s.readings.append((phoneme.phones(letters), 1.0, "letters", s.token.upper()))
            keep = set(self.archive_languages())
            translation = {l: f for l, f in (translation or {}).items() if l in keep}
            if any(s.acronym for s in slots):
                translation = {}            # NDTV "translated" to व्हील: acronyms have no meaning to translate
            variants = []
            if USE_SYNONYMS and translation and not any(s.name_like for s in slots if not s.optional):
                # Synonyms only for words, never names ("modi" -> ગાંધી by the
                # wrong sense, memory). Below exactness 0.85, so they can reach
                # Close but never Exact.
                try:
                    for lang, forms in synonyms.expand(translation).items():
                        if lang in keep:
                            for f in forms[:6]:
                                variants.append((f.replace("_", " "), 0.8, "synonym"))
                except Exception as e:
                    warnings.append(f"synonyms unavailable: {str(e)[:80]}")
            for lang, cands in (translit or {}).items():
                for rank, c in enumerate(cands[:TRANSLIT_TOPK]):
                    variants.append((c, 1.0 - 0.04 * rank, "transliteration"))
            for lang, forms in (translation or {}).items():
                for rank, f in enumerate(forms[:2]):
                    variants.append((f, 0.95 - 0.05 * rank, "translation"))
            for form, kind in aliases:
                variants.append((form, 1.0 if kind == "correct" else 0.95,
                                 "alias" if kind == "correct" else "asr_alias"))
            required = [s for s in slots if not s.optional]
            for form, conf, kind in variants:
                toks = _TOKEN.findall(form)
                if kind == "translation" and not self._name_translation_ok(required, toks):
                    continue
                if len(toks) in (len(slots), len(required)):
                    pairs = self._align(required, toks) if kind == "translation" \
                        else zip(slots if len(toks) == len(slots) else required, toks)
                    for s, t in pairs:
                        s.add_form(t, conf, kind)
                else:
                    phrases.append((form, conf, kind))
        for s in slots:
            if s.acronym and EXPAND_ACRONYMS:
                phrases += self._acronym_letters(s, single=len(slots) == 1)
                self._acronym_forms(s)
            elif s.acronym:
                # As typed only: no transliteration (MRAI read as "maai"), no
                # letter names (rk as "aar ke"), no sound-alikes.
                s.forms = {f: v for f, v in s.forms.items() if v[1] == "exact"}
                s.readings = [r for r in s.readings if r[2] == "exact"]
        return slots, phrases, warnings

    @staticmethod
    def _sounds_like(s, t):
        """Does translated token t sound like (and cover) name slot s?"""
        own = [r[0] for r in s.readings if r[2] in ("exact", "reading")] or [phoneme.phones(s.token)]
        ph = phoneme.phones(t)
        if len(ph) < NAME_TRANSLATION_COVER * len(own[0]):
            return 0.0
        sc = max(phoneme.score(q, ph) for q in own)
        return sc if sc >= NAME_TRANSLATION_SOUND else 0.0

    @classmethod
    def _align(cls, required, toks):
        """Pair a translation's tokens with the query's words. Translation
        reorders: "flood in assam" -> असम में बाढ़, and pairing by position
        gave "flood" the form असम -- 13 of 53 Exact rows were Assam news with
        no flood. A token that sounds like a name goes to that name; the rest
        go in order to the ordinary words, shortest (postpositions: में, के)
        dropped when there are more tokens than words."""
        pairs, used = [], set()
        for s in required:
            if s.name_like and not s.acronym:
                best = max(((cls._sounds_like(s, t), i) for i, t in enumerate(toks) if i not in used),
                           default=(0.0, None))
                if best[0]:
                    pairs.append((s, toks[best[1]])); used.add(best[1])
        words = [s for s in required if not (s.name_like and not s.acronym)]
        rest = [i for i in range(len(toks)) if i not in used]
        while len(rest) > len(words):
            rest.remove(min(rest, key=lambda i: len(toks[i])))
        pairs += list(zip(words, (toks[i] for i in rest)))
        return pairs

    @classmethod
    def _name_translation_ok(cls, required, toks):
        """A translation of a NAME is kept only if it still sounds like the
        name: एशिया for "asia" (0.69), सीतारमण (0.91). Names have no meaning to
        translate, and the translator reads them as words -- "som nath" came
        back किसी दिन ("some day"), "modi" ગાંધી, and "rahulgandhi" Telugu
        రాహుల్ alone, which put 2,794 segments of any Rahul in Exact. Words
        (flood -> बाढ़) are not checked; word order may change, so each name
        needs SOME token of the form that sounds like it and covers it."""
        return all(any(cls._sounds_like(s, t) for t in toks)
                   for s in required if s.name_like and not s.acronym)

    def _acronym_letters(self, s, single):
        """Letter-name spellings from translit_letters: joined (एनएचएआई) become
        slot forms, spaced (एन एच ए आई) become phrase variants -- the ASR writes
        both, and NHAI mostly spaced (memory: acronym_index)."""
        out = []
        tok = s.token
        if not tok.isalpha() or len(tok) > 6:
            return out
        for lang, table in translit_letters.LETTER_NAMES.items():
            names = [table.get(c) for c in tok]
            if not all(names):
                continue
            combos = list(itertools.islice(itertools.product(*[n[:2] for n in names]), 4))
            for rank, combo in enumerate(combos):
                conf = 1.0 - 0.03 * rank
                s.add_form("".join(combo), conf, "letters_joined")
                if single and len(combo) > 1:
                    out.append((" ".join(combo), conf, "letters_spaced"))
        return out

    def _acronym_forms(self, s):
        """An acronym is spoken as letters (एनडीटीवी) or as a word (नासा). When
        letter-reading spellings exist, the word-reading ones are dropped: NHAI
        read as a word is नहाई ("bathed") and ನಾಯಿ ("dog")."""
        letters = [r[0] for r in s.readings if r[2] == "letters"]
        if not letters:
            return
        def lettery(f):
            ph = phoneme.phones(f)
            return bool(ph) and max(phoneme.score(l, ph) for l in letters) >= 0.75
        lf = [f for f, (c, k) in s.forms.items() if k != "exact" and (k == "letters_joined" or lettery(f))]
        with self.conn() as con:           # keep only letter forms the archive actually holds
            cur = con.cursor()
            cur.execute("SELECT term FROM segments_vocab WHERE term = ANY(%s)", (lf,))
            lf = [r[0] for r in cur.fetchall()]
        if lf:
            s.forms = {f: v for f, v in s.forms.items() if v[1] == "exact" or f in lf}
            s.readings = [r for r in s.readings if r[2] in ("exact", "letters") or r[3] in s.forms]
            s.readings = [r for r in s.readings if r[2] != "exact" or len(s.readings) == 1] or s.readings

    # -- 2. candidate words per slot ---------------------------------------------
    def slot_words(self, slot, con):
        cur = con.cursor()
        short = slot.latin and len(slot.token) <= 3 and not any(r[2] == "letters" for r in slot.readings)
        if slot.acronym and not EXPAND_ACRONYMS:
            short = True                     # exact form (and its English inflections) only
        cand = {}                                   # term -> row

        def take(rows, channel):
            for term, script, phon, k1, doc in rows:
                c = cand.setdefault(term, {"script": script, "phon": phon, "k1": k1,
                                           "doc": doc or 0, "channels": set()})
                c["channels"].add(channel)

        base = ("SELECT v.term, v.script, v.phon, v.k1, sv.doc FROM search_vocab v "
                "LEFT JOIN segments_vocab sv ON sv.term = v.term WHERE ")
        forms = list(slot.forms)
        cur.execute(base + "v.term = ANY(%s)", (forms,))
        rows = cur.fetchall()
        take(rows, "exact")
        slot.attested = {}
        for term, script, _ph, _k, _d in rows:
            slot.attested.setdefault(script, []).append(term)
        # Inflections of every KNOWN spelling, in its own script: भूकंप ->
        # भूकंपाचे, ಪ್ರವಾಹ -> ಪ್ರವಾಹಕ್ಕೆ, flood -> flooding. Also the stem with a
        # short ending removed, because a translation may come back inflected
        # itself (వరదలు, plural) while the archive also says వరద.
        stems = set()
        for f, (conf, kind) in slot.forms.items():
            if kind in ("reading", "letters", "letters_joined") or len(f) < MIN_INFLECT_STEM or f not in {r[0] for r in rows}:
                continue
            if slot.acronym and kind != "exact":
                continue
            stems.add(f)
            # only a TRANSLATION may be trimmed: it can come back inflected
            # (వరదలు). A name may not -- निर्मला minus its matra is निर्मल, "pure".
            if kind in ("translation", "synonym") and phoneme.script_of(f) != "latin" and not slot.acronym:
                for cut in (1, 2):
                    if len(f) - cut >= 3:
                        stems.add(f[:-cut])
        if stems and not short:
            take(self._prefix(cur, base, "v.term", sorted(stems), 8), "inflection")
        if slot.latin and not short and len(slot.token) > 3:
            cur.execute("SET pg_trgm.similarity_threshold = %s", (trgm_threshold(slot.token),))
            # Every capped candidate query is ORDERED (closest spelling, then the
            # most-used, then alphabetical): a bare LIMIT took whichever rows lay
            # first on disk, so rewriting search_vocab (the nightly case stats)
            # changed results -- "chandra prakash" gained 13 Close "chatra prakar".
            cur.execute(base + "v.script = 'latin' AND v.term %% %s "
                        "ORDER BY similarity(v.term, %s) DESC, sv.doc DESC NULLS LAST, v.term LIMIT 60",
                        (slot.token, slot.token))
            take(cur.fetchall(), "spelling")
            cur.execute(base + "v.script = 'latin' AND v.term LIKE %s AND length(v.term) <= %s " + _ORD + "LIMIT 60",
                        (slot.token.replace("%", "") + "%", len(slot.token) + 4))
            take(cur.fetchall(), "spelling")
        if slot.latin and not short and len(slot.token) >= 5 and not slot.sound_only:
            self._did_you_mean(slot, cur)
        k1s = {phoneme.key1(r[0]) for r in slot.readings}
        k1s = {k for k in k1s if len(k) >= 2}
        k2s = {phoneme.key2(r[0]) for r in slot.readings if len(phoneme.key1(r[0])) >= 3}
        if slot.acronym and not EXPAND_ACRONYMS:
            k1s, k2s = set(), set()          # matched as typed: no sound-alikes at all
        if k1s:
            cur.execute(base + "v.k1 = ANY(%s) " + _ORD + "LIMIT %s", (list(k1s), PHONETIC_ROWS))
            take(cur.fetchall(), "phonetic")
        if not short:
            long_keys = [k for k in k1s if len(k) >= 3]
            if k2s:
                cur.execute(base + "v.k2 = ANY(%s) " + _ORD + "LIMIT %s", (list(k2s), PHONETIC_ROWS))
                take(cur.fetchall(), "phonetic_k2")
            if long_keys:
                take(self._prefix(cur, base, "v.k1", sorted(long_keys), 5), "phonetic_prefix")
                near = set()
                for k in long_keys:
                    b = near_budget(k)
                    if b:
                        for key, _d, _i in rf_process.extract(k, self.k1_list, scorer=Levenshtein.distance,
                                                              score_cutoff=b, limit=400):
                            near.add(key)
                near -= k1s
                if near:
                    cur.execute(base + "v.k1 = ANY(%s) " + _ORD + "LIMIT %s", (list(near), PHONETIC_ROWS))
                    take(cur.fetchall(), "phonetic_near")
        # score: cheap key similarity first, weighted phoneme distance for the best
        if len(cand) > DP_CANDIDATES:
            keep = {t: c for t, c in cand.items() if c["channels"] & {"exact", "spelling", "inflection"}}
            qk = [phoneme.key1(r[0]) for r in slot.readings]
            rest = sorted(((t, c) for t, c in cand.items() if t not in keep),
                          key=lambda kv: -max(fuzz.ratio(k, kv[1]["k1"]) for k in qk))
            cand = {**keep, **dict(rest[:max(0, DP_CANDIDATES - len(keep))])}
        words = {}
        for term, c in cand.items():
            info = self._score_word(slot, term, c, short)
            if info:
                words[term] = info
        if USE_WORDBANK:
            self._add_confusions(slot, words, cur)
        best = sorted(words.items(), key=lambda kv: (-kv[1]["exactness"], -kv[1]["score"], -kv[1]["doc"]))
        vetted = [kv for kv in best if kv[1]["exactness"] >= 0.75]
        others = [kv for kv in best if kv[1]["exactness"] < 0.75]
        slot.words = dict(vetted[:VETTED_PER_SLOT] + others[:WORDS_PER_SLOT])
        return slot.words

    def _did_you_mean(self, slot, cur):
        """Noisy channel for typos: if the typed word is rare and an English-
        channel spelling a few edits away is far commoner (fadnavsi -> fadnavis,
        190 segments), read the query as that word too, at its spelling
        similarity. A transposition costs two phoneme edits, so without this the
        cross-script spellings of the intended name are out of reach."""
        cur.execute("SELECT v.term, sv.doc, similarity(v.term, %s) FROM search_vocab v "
                    "JOIN segments_vocab sv ON sv.term = v.term "
                    "WHERE v.script = 'latin' AND v.term %% %s ORDER BY 3 DESC LIMIT 20",
                    (slot.token, slot.token))
        rows = cur.fetchall()
        own = next((d for t, d, _ in rows if t == slot.token), 0) or 0
        for term, doc, _sim in rows:
            if term == slot.token or not doc or doc < max(10, 10 * own):
                continue
            spell = fuzz.ratio(slot.token, term) / 100
            if spell >= 0.8 and Levenshtein.distance(slot.token, term, weights=(1, 1, 1)) <= 2:
                ph = phoneme.phones(term)
                if ph and not any(r[0] == ph for r in slot.readings):
                    slot.readings.append((ph, 1.0, "did_you_mean", term))
                    slot.corrected = term

    def _prefix(self, cur, base, col, prefixes, extra):
        """Prefix lookups as one UNION ALL of indexed range scans. A single
        `LIKE ANY(array)` cannot use the btree and scanned all 2.8M words."""
        if not prefixes:
            return []
        parts, args = [], []
        for p in prefixes[:120]:
            parts.append(f"({base}{col} LIKE %s AND length({col}) <= %s {_ORD}LIMIT 400)")
            args += [p.replace("\\", "").replace("%", r"\%").replace("_", r"\_") + "%", len(p) + extra]
        cur.execute(" UNION ALL ".join(parts), args)
        return cur.fetchall()

    def _score_word(self, slot, term, c, short):
        form = slot.forms.get(term)
        exactness, kind = 0.0, None
        if form:
            exactness, kind = form[0], form[1]
        best_ph, best_r, prefix_gain = 0.0, None, False
        if c["phon"]:
            readings = slot.readings
            if len(readings) > 4:
                # A term like "earthquake" carries ~60 readings (translations,
                # synonyms, scripts). Pick the few that can win with a C-speed
                # ratio, then run the weighted distance only on those: this
                # stage was 7-8 s of a 10 s search.
                ph_list = [r[0] for r in readings]
                top = rf_process.extract(c["phon"], ph_list, scorer=fuzz.partial_ratio, limit=3)
                readings = [readings[i] for _p, _s, i in top] + [r for r in readings[:1] if r[2] == "exact"]
            for ph, conf, rkind, src in readings:
                full = phoneme.score(ph, c["phon"])
                pre = phoneme.score(ph, c["phon"], prefix=True) if not short and len(ph) >= 4 else 0.0
                s = conf * max(full, pre)
                if s > best_ph:
                    best_ph, best_r, prefix_gain = s, (ph, rkind, src), pre > full + 0.05
        # inflection of a known spelling in the same script: फडणवीसांनी from
        # फडणवीस, भूकंपाचे from भूकंप, flooding from flood, వరద from వరదలు
        if not exactness and "inflection" in c["channels"]:
            for f, (conf, fkind) in slot.forms.items():
                if fkind in ("reading", "letters") or phoneme.script_of(f) != c["script"]:
                    continue
                trim = fkind in ("translation", "synonym") and c["script"] != "latin"
                stem_ok = term.startswith(f) or (trim and (
                    (len(f) - len(term) in (1, 2) and f.startswith(term))
                    or any(term.startswith(f[:-k]) for k in (1, 2) if len(f) - k >= 3)))
                if c["script"] == "latin":
                    stem_ok = term.startswith(f) and term[len(f):] in LATIN_SUFFIXES
                elif len(f) < MIN_INFLECT_STEM and term != f:
                    stem_ok = False
                if stem_ok and len(term) - len(f) <= 8 and len(term) >= 3:
                    e = (0.9 if fkind == "exact" else 0.85) * conf
                    if e > exactness:
                        exactness, kind = e, fkind + "+inflection"
        same = slot.attested.get(c["script"]) or [f for f in slot.forms if phoneme.script_of(f) == c["script"]]
        spell = max((fuzz.ratio(f, term) / 100 for f in same), default=0.0)
        # In a script where this slot already has an ATTESTED spelling (a known
        # form the corpus holds), a sound-alike must also LOOK like it: that keeps
        # inflections and garbles (ट्रंपों, दडणवीस) and drops unrelated words that
        # merely sound close to a short name (trap/troops/तरपाल for "trump").
        # Sound alone decides only where no spelling is known.
        attested = slot.attested.get(c["script"])
        if exactness:
            pass
        elif "spelling" in c["channels"] and spell >= max(0.75, trgm_threshold(slot.token)) and not short:
            kind = "spelling"
        elif best_r and best_ph >= (ACRONYM_PHON if slot.acronym else phon_threshold(best_r[0])) \
                and not (short and best_ph < 0.97) \
                and (not attested or spell >= ATTESTED_SPELL or best_ph >= 0.97):
            kind = "phonetic+inflection" if prefix_gain else "phonetic"
        else:
            return None
        score = max(exactness, best_ph, spell if kind == "spelling" else 0.0)
        return {"score": round(score, 3), "exactness": round(exactness, 3), "phoneme": round(best_ph, 3),
                "spelling": round(spell, 3), "kind": kind, "doc": c["doc"], "script": c["script"],
                "via": best_r[2] if best_r else None}

    def _add_confusions(self, slot, words, cur):
        """Observed ASR garbles of a word we already trust (asr_confusions)."""
        trusted = [t for t, w in words.items() if w["exactness"] >= 0.85 or w["phoneme"] >= 0.9]
        if not trusted:
            return
        cur.execute("SELECT c.observed_form, c.expected_form, c.probability, v.script, v.phon, sv.doc "
                    "FROM asr_confusions c JOIN search_vocab v ON v.term = c.observed_form "
                    "LEFT JOIN segments_vocab sv ON sv.term = c.observed_form "
                    "WHERE c.expected_form = ANY(%s)", (trusted,))
        for obs, exp, prob, script, phon, doc in cur.fetchall():
            if obs in words:
                continue
            parent = words[exp]
            words[obs] = {"score": round(parent["score"] * 0.9, 3), "exactness": round(0.75 * parent["score"], 3),
                          "phoneme": parent["phoneme"], "spelling": 0.0, "kind": "asr_confusion",
                          "doc": doc or 0, "script": script, "via": exp}

    # -- 3. candidate segments ------------------------------------------------------
    def _fetch(self, expr, cap, restrict, filters=None):
        """Match set via the GIN bitmap, THEN newest-first. A plain ORDER BY id
        DESC LIMIT makes the planner walk the primary key backwards filtering
        every row (4.7 s for one phrase, against 0.3 s to count the same set).

        filters: {"channels": [...], "from": "...", "to": "..."} -- the
        dashboard filter bar. Times are the moment the words were SAID (slot
        air_time + segment offset), exactly as the dashboard's own search."""
        where, args = "s.tsv @@ to_tsquery('hindi_fts', %s)", [expr]
        if restrict is not None:
            where += " AND s.id = ANY(%s)"
            args.append(restrict)
        f = filters or {}
        if f.get("min_id"):
            # Lets the planner use the partial GIN index over recent segments
            # (idx_segments_tsv_recent, "WHERE id >= N"): the literal must imply
            # the index predicate, so it is inlined, never a server-side param.
            where += f" AND s.id >= {int(f['min_id'])}"
        conds = []
        said = ("to_char((fl.air_time)::timestamp + make_interval(secs => trunc((h.start_sec)::numeric)::int), "
                "'YYYY-MM-DD HH24:MI:SS')")
        if f.get("channels"):
            conds.append("fl.channel_slug = ANY(%s)")
            args.append(list(f["channels"]))
        if f.get("from"):
            conds.append(f"{said} >= %s")
            args.append(f["from"])
        if f.get("to"):
            conds.append(f"{said} <= %s")
            args.append(f["to"])
        if conds:
            # The word match FIRST, through the GIN index and fenced off by
            # MATERIALIZED; the filters after, on that set. Joined into one
            # query the planner misjudges the tsquery (2.28M rows expected, 30k
            # real), walks all 37k slots and reads every segment of each: 42 s
            # for "kishan reddy" against 0.3 s (2026-09-27, 6.5M segments, the
            # 14-day search floor on).
            m = ("hits AS MATERIALIZED (SELECT s.id, s.slot_id, s.start_sec FROM segments s WHERE " + where + "), "
                 "m AS MATERIALIZED (SELECT h.id FROM hits h JOIN slots fl ON fl.id = h.slot_id WHERE "
                 + " AND ".join(conds) + ")")
        else:
            m = f"m AS MATERIALIZED (SELECT s.id FROM segments s WHERE {where})"
        sql = (f"WITH {m}, "
               "top AS (SELECT id FROM m ORDER BY id DESC LIMIT %s) "
               "SELECT s.id, s.text, s.tsv::text, s.start_sec, sl.language, sl.channel_slug, sl.air_time, "
               "(SELECT count(*) FROM m) "
               "FROM top JOIN segments s USING (id) JOIN slots sl ON sl.id = s.slot_id")
        with self.conn() as con:
            cur = con.cursor()
            # A big OR of spellings makes the planner expect most of the table
            # and seq-scan 6.2M rows: "modi" counted in 33.4 s that way and in
            # 1.9 s through the GIN index.
            cur.execute("SET enable_seqscan = off")
            if f.get("min_id"):
                # With an id range the planner walks the primary key and checks
                # every row's words (48-56 s); bitmap scans only make it read the
                # recent partial GIN index instead: modi 3.0 -> 1.0 s, stock
                # market 7.0 -> 1.5 s, identical rows (2026-09-27).
                cur.execute("SET enable_indexscan = off")
            cur.execute(sql, args + [cap])
            rows = cur.fetchall()
            cur.execute("RESET enable_seqscan")
            cur.execute("RESET enable_indexscan")
        total = rows[0][-1] if rows else 0
        return [r[:-1] for r in rows], total

    def _count(self, cur, expr, restrict):
        sql = "SELECT count(*) FROM segments s WHERE s.tsv @@ to_tsquery('hindi_fts', %s)"
        args = [expr]
        if restrict is not None:
            sql += " AND s.id = ANY(%s)"
            args.append(restrict)
        cur.execute(sql, args)
        return cur.fetchone()[0]

    # -- 4. rerank ------------------------------------------------------------------
    @staticmethod
    def _positions(tsv):
        pos = {}
        for lexeme, p in _TSV.findall(tsv):
            pos[lexeme.replace("''", "'")] = [int(re.sub(r"[A-D]", "", x)) for x in p.split(",")]
        return pos

    def _score_all(self, rows, req):
        """Score every fetched segment. Returns (results, {id: lexemes}) for
        _context. A big set goes to the pool in contiguous chunks and comes back
        in order: _context takes the top 500 Exact by score, and a stable sort
        breaks score ties by list order."""
        items = list(rows.values())
        pool = _get_score_pool() if len(items) >= SCORE_POOL_MIN_ROWS else None
        if pool is not None:
            size = -(-len(items) // (SCORE_WORKERS * 3))
            try:
                parts = pool.map_async(_score_chunk, [(items[i:i + size], req)
                                                      for i in range(0, len(items), size)]).get(SCORE_POOL_TIMEOUT)
            except Exception as e:
                # A worker that died takes its tasks with it and every later map
                # would wait forever; start a fresh pool next time, score here now.
                print(f"scoring pool failed ({e!r}); scored in-process", flush=True)
                _drop_score_pool()
            else:
                results, parsed = [], {}
                for part in parts:
                    for res, lex in part:
                        results.append(res)
                        parsed[res["id"]] = lex
                return results, parsed
        parsed = {r[0]: self._positions(r[2]) for r, _l in items}
        return [self._score_segment(r, lvl, req, parsed[r[0]]) for r, lvl in items], parsed

    def _score_rows(self, rows, req):
        """_score_all for a few slots over many rows, the other way round: each
        row's words (~100) are looked up in the slots' word lists (up to 550)
        instead of every listed word in the row. The same best match per slot
        (ties in list order), the same bands -- "pm modi"'s 14,386 full-form
        rows scored in ~1 s instead of 5 s on the pool."""
        rank = [{w: i for i, w in enumerate(s.words)} for s in req]
        level = "single" if len(req) == 1 else "all"
        results, parsed = [], {}
        for row in rows:
            pos = parsed[row[0]] = _LazyPositions(_TSV.findall(row[2]))
            lite = [types.SimpleNamespace(token=s.token, latin=s.latin,
                                          words={w: s.words[w] for w in sorted((w for w in pos if w in rk),
                                                                               key=rk.get)})
                    for s, rk in zip(req, rank)]
            results.append(self._score_segment(row, level, lite, pos))
        return results, parsed

    @staticmethod
    def _score_segment(row, level, req, pos):
        sid, text, tsv, start, lang, channel, air = row
        matched = []
        for i, s in enumerate(req):
            best = None
            for w, info in s.words.items():
                if w in pos and (best is None or (info["exactness"], info["score"]) > (best[1]["exactness"], best[1]["score"])):
                    best = (w, info)
            matched.append(best)
        hit = [m for m in matched if m]
        coverage = len(hit) / len(req) if req else 0.0
        phrase_hit = level == "phrase_variant"
        if len(req) > 1 and len(hit) == len(req):
            # in order, each within PHRASE_GAP of the previous (touching, for 1-2 letter words)
            gap = 1 if any(len(s.token) <= 2 and s.latin for s in req) else PHRASE_GAP
            chains = [sorted(pos[m[0]]) for m in matched]
            ends = set(chains[0])
            for nxt in chains[1:]:
                ends = {q for q in nxt for p in ends if 0 < q - p <= gap}
            phrase_hit = phrase_hit or bool(ends)
            spread = max(min(c) for c in chains) - min(min(c) for c in chains)
            context = 1.0 if phrase_hit else 0.7 if spread <= 8 else 0.5
        elif len(req) == 1:
            context = 1.0 if hit else 0.0
        else:
            context = 0.3 * coverage
        if level == "phrase_variant" and not hit:
            coverage, context = 1.0, 1.0
        if level == "semantic" and not hit:
            coverage, context = 0.0, 0.0
        ex = [m[1]["exactness"] for m in hit] or ([1.0] if level == "phrase_variant" else [0.0])
        ph = [m[1]["phoneme"] for m in hit] or [1.0 if level == "phrase_variant" else 0.0]
        sp = [m[1]["spelling"] for m in hit] or [0.0]
        exact = (sum(ex) / len(req)) * (1.0 if phrase_hit or len(req) == 1 else 0.6)
        spelling = sum(sp) / len(req)
        phon = sum(ph) / len(req)
        scores = {"exact": exact, "spelling": spelling, "phoneme": phon, "context": context, "semantic": 0.0}
        final = sum(WEIGHTS[k] * v for k, v in scores.items())
        together = phrase_hit or len(req) == 1
        if coverage == 1.0 and together and min(ex) >= 0.85:
            band = "exact"
        elif coverage == 1.0 and together and min(max(m[1]["exactness"], m[1]["phoneme"]) for m in hit or [(0, {"exactness": 1, "phoneme": 1})]) >= 0.78:
            band = "close"
        elif coverage == 1.0 and not together:
            # A word search: "stock" and "market" in one segment but apart is
            # not the term stock market (user, 2026-09-23).
            band = "distant"
        elif coverage < 1.0 and any(m and (m[1]["exactness"] >= 0.85 or m[1]["phoneme"] >= 0.88) for m in matched):
            band = "partial"
        else:
            band = "distant"
        reason = "; ".join(f"{req[i].token} → {m[0]} ({m[1]['kind']}, {m[1]['score']:.2f})"
                           for i, m in enumerate(matched) if m) or "phrase variant"
        if coverage == 1.0 and not together:
            reason += " [words apart]"
        return {"id": sid, "band": band, "score": round(final, 4), "scores": {k: round(v, 3) for k, v in scores.items()},
                "phrase_context": round(context, 3),
                "language": lang, "channel": channel, "air_time": air, "start_sec": start, "text": text,
                "matched": [{"slot": req[i].token, "word": m[0], "kind": m[1]["kind"], "score": m[1]["score"]}
                            for i, m in enumerate(matched) if m],
                "highlight": sorted({w for sl in req for w in sl.words if w in pos}),
                "reason": reason}

    # -- the whole pipeline --------------------------------------------------------
    def segmentations(self, query):
        """Alternative spacings of a Latin query: a long word split into two
        common words (chandraprakash -> chandra prakash, mahaveer -> maha veer)
        and a 2-3 word query joined, if the joined sound exists in the archive
        (chandra prakash -> chandraprakash) or the transcripts write the joined
        word itself (smart works -> smartworks, pay tm -> paytm)."""
        toks = _TOKEN.findall(unicodedata.normalize("NFC", query or ""))
        if not toks or len(toks) > 3 or not all(phoneme.script_of(t) == "latin" for t in toks):
            return []
        low = [t.lower() for t in toks]
        typed_acr = [t.isupper() and len(t) >= 2 for t in toks]
        alts = []
        if 2 <= len(low) <= 3 and all(len(t) >= 2 and t not in STOP for t in low) and not any(typed_acr):
            joined = "".join(low)
            if self._sound_join(low):
                alts.append(joined)
            elif self._written(joined):
                # k1_doc holds only Indic sounds, so a name the English channels
                # write as one word was never joined: "smart works" missed all
                # 42 SmartWorks chunks, "pay tm" 879 paytm (user, 2026-09-30).
                # Written attests the spelling itself, so a 2-letter part is fine.
                alts.append(joined)
        best = None
        for i, t in enumerate(low):
            if len(t) < SPLIT_MIN_LEN or typed_acr[i] or not t.isalpha():
                continue
            for cut in range(3, len(t) - 2):
                a, b = t[:cut], t[cut:]
                if a not in self.latin_names or b not in self.latin_names:
                    continue
                ka, kb = phoneme.key1(phoneme.phones(a)), phoneme.key1(phoneme.phones(b))
                if len(ka) < 2 or len(kb) < 2:
                    continue
                d = min(self.k1_doc.get(ka, 0), self.k1_doc.get(kb, 0))
                if d >= SPLIT_MIN_DOC and (best is None or d > best[0]):
                    best = (d, " ".join(low[:i] + [a, b] + low[i + 1:]))
        if best:
            alts.append(best[1])
        return [a for a in dict.fromkeys(alts) if a != " ".join(low)][:2]

    def _sound_join(self, parts):
        """Joined by SOUND: every part 3+ letters and the joined sound an Indic word."""
        return all(len(t) >= 3 for t in parts) and \
            bool(self.k1_doc.get(phoneme.key1(phoneme.phones("".join(parts)))))

    def _written(self, term):
        """Is `term` a word some transcript writes (segments_vocab)?"""
        with self.conn() as con:
            cur = con.cursor()
            cur.execute("SELECT 1 FROM segments_vocab WHERE term = %s AND doc > 0", (term,))
            return cur.fetchone() is not None

    @staticmethod
    def acronym_letters(query):
        """Letters of an abbreviation typed as the WHOLE query, else None: one word
        of 2-6 letters in capitals (MRAI, RK) or with no vowel (gst), or 2-6
        single letters (M R A I, M.R.A.I.)."""
        toks = _TOKEN.findall(unicodedata.normalize("NFC", query or ""))
        if not toks or not all(t.isascii() and t.isalpha() for t in toks):
            return None
        if len(toks) == 1:
            t = toks[0]
            if 2 <= len(t) <= ACRONYM_MAX and (t.isupper() or not re.search(r"[aeiouy]", t, re.I)):
                return t.lower()
            return None
        if 2 <= len(toks) <= ACRONYM_MAX and all(len(t) == 1 for t in toks):
            return "".join(toks).lower()
        return None

    def _acronym_forms(self, letters):
        """(tsquery, [compiled pattern per script]) for the letter sequence."""
        scripts = sorted({_ACR_SCRIPTS[l] for l in self.archive_languages() if l in _ACR_SCRIPTS})
        tables = {sc: t for sc in scripts if (t := _acronym_table(sc)) and all(c in t for c in letters)}
        plans, want = [], set()
        for sc, t in tables.items():
            for cuts in _groupings(len(letters)):
                groups = [["".join(p) for p in itertools.islice(itertools.product(*[t[c] for c in letters[a:b]]), 16)]
                          for a, b in cuts]
                plans.append(groups)
                want.update(w for g in groups for w in g)
        with self.conn() as con:
            cur = con.cursor()
            cur.execute("SELECT term FROM segments_vocab WHERE term = ANY(%s)", (sorted(want),))
            have = {r[0] for r in cur.fetchall()}
        # English channels: MRAI, and M.R.A.I. / M R A I (punctuation is blanked
        # before indexing, so both are the letters in a row).
        clauses = [_lex(letters), " <-> ".join(_lex(c) for c in letters)]
        for groups in plans:
            kept = [[w for w in g if w in have] for g in groups]
            if all(kept):
                clauses.append(" <-> ".join(_or([_lex(w) for w in g]) for g in kept))
        pats = [re.compile(_ACR_SEP.join(re.escape(c) for c in letters), re.I)]
        for t in tables.values():
            pats.append(re.compile(_ACR_SEP.join("(?:" + "|".join(sorted(map(re.escape, t[c]), key=len, reverse=True)) + ")"
                                                 for c in letters)))
        return _or(clauses), pats, len(clauses)

    # -- who a Partial row is about -------------------------------------------------
    def label_partials(self, res, query):
        """r["who"] = {"key", "label"} on every Partial result: the name the
        transcript writes next to the matched word. A Partial row of a name
        matched only part of it, and that is mostly OTHER people: "dk joshi"
        found Vivek Joshi 801 times and Pralhad Joshi 55 (user, 2026-10-04:
        group them, offline, nothing hidden). The ONE rare word next to the
        match -- or a run of letter names, डी के -- is the group, merged across
        scripts by sound (विवेक = Vivek); a match that only sounds like the
        query word (जोश for joshi) is grouped by that word. Transcripts and
        word counts only. Rows it cannot place get no "who" (shown as Others)."""
        part = [r for r in res.get("results", []) if r.get("band") == "partial"]
        slots = _TOKEN.findall(unicodedata.normalize("NFC", query or "").lower())
        if not part or not slots:
            return
        letters = self._letter_names_once()
        placed, need = [], set()
        for r in part:
            m = max(r.get("matched") or [], key=lambda x: x["score"], default=None)
            toks = _TOKEN.findall(r.get("text") or "")
            pos = None
            if m:
                w = m["word"].lower()
                pos = next((i for i, t in enumerate(toks) if t.lower() == w), None)
            if pos is not None:
                placed.append((r, m, toks, pos))
                need.update(t.lower() for t in toks[max(0, pos - 2):pos + 3])
        docs = self._word_docs(need)
        common = WHO_COMMON_SHARE * max(1, self.n_segments)
        # One group per name across scripts: the sound key without h or a final y,
        # so सोनिया (suniy) meets Sonia (suni) and प्रहलाद (prhld) Pralhad (prlhd).
        sound = lambda w: re.sub("h", "", phoneme.key1(phoneme.phones(w.lower()))).rstrip("y") or w.lower()
        for r, m, toks, pos in placed:
            if m["score"] < WHO_SPELLING:
                r["who"] = {"key": "~" + sound(m["word"]), "label": f"Only sounds like it: {m['word']}"}
                continue
            # the surname looks left for a first name, a first name right for a surname
            step = -1 if (m["slot"] == slots[-1] or m["slot"] not in slots[:1]) else 1
            run, j = [], pos + step
            while 0 <= j < len(toks) and len(run) < 2 and toks[j] in letters:
                run.append(toks[j])
                j += step
            near = []
            # Two letter names are initials (डी के जोशी) unless both are everyday
            # words: जी के after राहुल is "ji's", not G.K. (डी 122k segments,
            # जी 460k, के 2.5M).
            if len(run) == 2 and min(docs.get(w.lower(), 0) for w in run) < WHO_LETTER_WORD_DOC:
                near = run[::-1] if step < 0 else run
            elif 0 <= pos + step < len(toks) and not toks[pos + step].isdigit() \
                    and docs.get(toks[pos + step].lower(), 0) <= common:
                near = [toks[pos + step]]
            if near:
                words = near + [toks[pos]] if step < 0 else [toks[pos]] + near
                r["who"] = {"key": "|".join(sound(w) for w in near), "label": " ".join(words)}
            else:
                r["who"] = {"key": "-" + m["slot"],
                            "label": f"{toks[pos]} (no {'first' if step < 0 else 'other'} name)"}

    def _letter_names_once(self):
        if getattr(self, "_letters_cache", None) is None:
            self._letters_cache = self._letter_names()
        return self._letters_cache

    def _word_docs(self, words):
        """{word: segments holding it}, from segments_vocab, remembered."""
        cache = self.__dict__.setdefault("_doc_cache", {})
        need = [w for w in words if w not in cache]
        if need:
            with self.conn() as con:
                cur = con.cursor()
                cur.execute("SELECT term, doc FROM segments_vocab WHERE term = ANY(%s)", (need,))
                got = dict(cur.fetchall())
            if len(cache) > 500000:
                cache.clear()
            for w in need:
                cache[w] = got.get(w) or 0
        return {w: cache.get(w, 0) for w in words}

    def _letter_names(self):
        """Every letter name in the archive's scripts."""
        scripts = {_ACR_SCRIPTS[l] for l in self.archive_languages() if l in _ACR_SCRIPTS}
        return {n for sc in scripts for v in (_acronym_table(sc) or {}).values() for n in v}

    @staticmethod
    def _acronym_span(text, pats, strict, names):
        """The letters as written in text, or None. strict (a Partial run): in
        English only in capitals -- "Rai" and "hai" are words, not R-A-I, H-A-I --
        and not running on into another letter: आई आर डी ए followed by आई is
        IRDAI, and पी एस सी after यू is UPSC, not PSC."""
        for i, pat in enumerate(pats):
            for m in pat.finditer(text):
                if not _word_edge(text, m.start(), m.end()):
                    continue
                span = m.group(0).strip(" .-/'’")
                if strict:
                    if i == 0 and not re.sub(r"[\s.\-/'’]", "", span).isupper():
                        continue
                    if any(w in names or (len(w) == 1 and w.isupper())
                           for w in _neighbours(text, m.start(), m.end()) if w):
                        continue
                return span
        return None

    def _search_acronym(self, letters, restrict=None, limit=None, filters=None):
        """An abbreviation: its letters in order and touching, in any script, is
        Exact. The same with one letter off either end (_acronym_shorter) is
        Partial."""
        t0 = time.time()
        runs = [letters] + _acronym_shorter(letters)

        def fetch(run):
            expr, pats, n = self._acronym_forms(run)
            rows, total = self._fetch(expr, CAP["all"], restrict, filters)
            return pats, n, rows, total

        with ThreadPoolExecutor(len(runs)) as ex:
            fetched = list(ex.map(fetch, runs))
        name = letters.upper()
        names = self._letter_names() if len(runs) > 1 else set()
        results, seen, spans = [], set(), collections.Counter()
        n_forms, by_plan = 0, {}
        for run, (pats, n, rows, total) in zip(runs, fetched):
            partial = run != letters
            n_forms += n
            by_plan[run.upper() if partial else "abbreviation"] = total
            band, kind = ("partial", "shorter letters") if partial else ("exact", "letters")
            score = round(len(run) / len(letters), 2)
            for sid, text, tsv, start, lang, channel, air in rows:
                if sid in seen:
                    continue
                span = self._acronym_span(text, pats, partial, names)
                if span is None:
                    if partial:
                        continue
                    span = name
                seen.add(sid)
                spans[(span, kind)] += 1
                results.append({"id": sid, "band": band, "score": score,
                                "scores": {"exact": score, "spelling": score, "phoneme": score, "context": 1.0,
                                           "semantic": 0.0},
                                "phrase_context": 1.0, "language": lang, "channel": channel, "air_time": air,
                                "start_sec": start, "text": text,
                                "matched": [{"slot": name, "word": span, "kind": kind, "score": score,
                                             "letters": run.upper()}],
                                "highlight": [span],
                                "reason": f"{name} → {span} (one letter short)" if partial
                                          else f"{name} → {span} (letters in order)"})
        order = {b: i for i, b in enumerate(BANDS)}
        results.sort(key=lambda r: (order[r["band"]], -r["id"]))
        counts = collections.Counter(r["band"] for r in results)
        return {"query": name, "took_ms": round(1000 * (time.time() - t0)), "timing_ms": {},
                "warnings": [], "total": len(results), "matched_by_plan": by_plan,
                "semantic": False, "counts": {b: counts.get(b, 0) for b in BANDS},
                "understanding": [{"token": name, "optional": False, "did_you_mean": None, "name_like": False,
                                   "acronym": True,
                                   "forms": [w for (w, k), _ in spans.most_common() if k == "letters"][:12],
                                   "words": [{"word": w, "kind": k, "doc": n} for (w, k), n in spans.most_common(25)],
                                   "n_words": len(spans)}],
                "phrase_variants": [], "abbreviation_forms": n_forms,
                "results": results[:limit] if limit else results}

    def search(self, query, restrict=None, limit=None, filters=None):
        """The query as typed and its alternative spacings (_search_spacings).
        A query that starts with initials (DK Joshi, R K Puram, CM Yogi) also
        gets those initials written as letters right before the rest, in any
        script (_search_initials): डी के जोशी, ડીકે જોશી, D.K. Joshi. A query
        holding an abbreviation of the approved list also gets its full forms
        (_search_full_forms): cm yogi -> मुख्यमंत्री योगी. Both only ADD rows or
        raise their band; nothing the typed query finds is lost."""
        letters = self.acronym_letters(query)
        init = None if letters else self._initials(query)
        ff = self._full_form_query(query) if USE_FULL_FORMS else None
        if init is None and ff is None:
            return self._search_acronym(letters, restrict, limit, filters) if letters \
                else self._search_spacings(query, restrict, limit, filters)
        # The words beside the initials or the abbreviation are understood ONCE:
        # "cm yogi" needs "yogi" for both, and the translate service is serial.
        rests = list(dict.fromkeys(x for x in (init and init[1], ff and ff.get("rest")) if x))
        with ThreadPoolExecutor(3 + len(rests)) as ex:
            prepared = {rest: ex.submit(self._rest_slots, rest) for rest in rests}
            fb = ex.submit(self._search_acronym, letters, restrict, None, filters) if letters \
                else ex.submit(self._search_spacings, query, restrict, None, filters)
            fi = ex.submit(self._search_initials, init[0], init[1], restrict, filters,
                           prepared[init[1]]) if init else None
            ffut = ex.submit(self._search_full_forms, ff, restrict, filters,
                             prepared.get(ff.get("rest"))) if ff else None
            base = fb.result()
            extras = [("initials", fi.result() if fi else None), ("full_forms", ffut.result() if ffut else None)]
        order = {b: i for i, b in enumerate(BANDS)}
        by_id = {r["id"]: r for r in base["results"]}
        took = [base["took_ms"]]
        for what, extra in extras:
            if extra is None:
                continue
            added = 0
            for r in extra["results"]:
                cur = by_id.get(r["id"])
                if cur is None or order[r["band"]] < order[cur["band"]]:
                    by_id[r["id"]] = r
                    added += 1
            base["warnings"] = list(dict.fromkeys(base["warnings"] + extra["warnings"]))
            took.append(extra["took_ms"])
            if what == "initials":
                base["initials"] = {"letters": init[0].upper(), "found": len(extra["results"]), "added": added,
                                    "took_ms": extra["took_ms"]}
            else:
                base["full_forms"] = dict(extra["info"], found=len(extra["results"]), added=added,
                                          took_ms=extra["took_ms"])
        results = sorted(by_id.values(), key=lambda r: (order[r["band"]], -r["score"], -r["id"]))
        counts = collections.Counter(r["band"] for r in results)
        base.update(results=results[:limit] if limit else results, total=len(results),
                    counts={b: counts.get(b, 0) for b in BANDS}, took_ms=max(took))
        return base

    def _rest_slots(self, rest):
        """(required slots with their words, warnings) for the words beside
        initials or an abbreviation."""
        slots, _phrases, warnings = self.understand(rest)
        req = [s for s in slots if not s.optional]
        if req:
            with ThreadPoolExecutor(min(4, len(req))) as ex:
                list(ex.map(self._slot_words_con, req))
        return req, warnings

    # -- abbreviation full forms (the approved list, FullForms) ------------------------
    def _abbr_typed_ok(self, tok):
        """May a typed word be read as a listed abbreviation? Not when it is an
        everyday English word typed as one: "in" is the word, IN the Indian Navy.
        The test understand() uses: capitals or no vowel is an abbreviation; else
        it is one unless the English channels write it in lower case."""
        if not tok.isascii() or tok.isupper() or not re.search(r"[aeiouy]", tok, re.I):
            return True
        with self.conn() as con:
            cur = con.cursor()
            cur.execute("SELECT cap_n, upper_ratio FROM search_vocab WHERE term = %s", (tok.lower(),))
            row = cur.fetchone()
        return not (row and (row[0] or 0) >= 5 and (row[1] or 0.0) < ACRONYM_UPPER_RATIO)

    def _full_form_query(self, query):
        """What the approved list says about a query, or None:
          {"mode": "abbr", "entries", "name", "rest"} -- it holds a listed
            abbreviation (the first one; rest = the other words, "" if none);
          {"mode": "reverse", "entries", "name"} -- the whole query is the full
            form of a "both ways" abbreviation."""
        by_abbr, by_form = self.full_forms.get()
        raw = _TOKEN.findall(unicodedata.normalize("NFC", query or ""))
        if not by_abbr or not raw:
            return None
        low = FullForms.key(query)
        if low in by_form:
            ents = by_form[low]
            return {"mode": "reverse", "entries": ents, "name": " ".join(raw),
                    "rest": "", "abbr": "/".join(dict.fromkeys(e["abbr"] for e in ents))}
        if 2 <= len(low) <= ACRONYM_MAX and all(len(t) == 1 and t.isascii() and t.isalpha() for t in low):
            ents = by_abbr.get(("".join(low),))           # C M, C.M.
            if ents:
                return {"mode": "abbr", "entries": ents, "name": ents[0]["abbr"], "rest": ""}
        for i in range(len(low)):
            for n in range(min(FULL_FORM_MAX_TOKENS, len(low) - i), 0, -1):
                ents = by_abbr.get(low[i:i + n])
                if not ents or (n == 1 and not self._abbr_typed_ok(raw[i])):
                    continue
                rest = raw[:i] + raw[i + n:]
                # a word of one or two letters beside it: see _search_full_forms
                if any(t.isascii() and len(t) <= 2 and t.lower() not in STOP for t in rest):
                    return None
                return {"mode": "abbr", "entries": ents, "name": ents[0]["abbr"], "rest": " ".join(rest),
                        "at": "start" if i == 0 else "end" if i + n == len(raw) else "middle"}
        return None

    def _search_full_forms(self, ff, restrict=None, filters=None, prepared=None):
        """Segments that say a full form of the abbreviation (ff from
        _full_form_query). Alone: every one is Exact. With other words: one
        query, the full forms AND the words, banded by how well the words
        matched where the full form touches them in the order typed
        (मुख्यमंत्री योगी for "cm yogi"); anywhere else in the segment is
        Distant. Reverse (a both-ways full form typed alone): the
        abbreviation's letters, as if typed (_search_acronym's Exact)."""
        t0 = time.time()
        entries, name = ff["entries"], ff["name"]
        info = {"abbreviation": ff.get("abbr") or name, "mode": ff["mode"],
                "meanings": [e["full"] for e in entries]}
        forms = [(e, f) for e in entries for f in e["forms"]]
        expr = _or([e["expr"] for e in entries])
        out, warnings = [], []
        if ff["mode"] == "reverse":
            for e in entries:
                letters = e["abbr"].lower()
                if letters.isascii() and letters.isalpha() and 2 <= len(letters) <= ACRONYM_MAX:
                    res = self._search_acronym(letters, restrict, None, filters)
                    for r in res["results"]:
                        if r["band"] == "exact":
                            out.append(dict(r, reason=f"{name} = {e['abbr']}: " + r["reason"]))
        if not ff["rest"]:
            rows, _total = self._fetch(expr, CAP["all"], restrict, filters)
            for sid, text, tsv, start, lang, channel, air in rows:
                hit = FullForms.in_tsv(tsv, forms)
                e, f, words = hit if hit else (entries[0], entries[0]["forms"][0], [])
                said = " ".join(words) or f["text"]
                out.append({"id": sid, "band": "exact", "score": 1.0,
                            "scores": {"exact": 1.0, "spelling": 1.0, "phoneme": 1.0, "context": 1.0,
                                       "semantic": 0.0},
                            "phrase_context": 1.0, "language": lang, "channel": channel, "air_time": air,
                            "start_sec": start, "text": text,
                            "matched": [{"slot": name, "word": said, "kind": f"full form of {e['abbr']}: {e['full']}",
                                         "score": 1.0}],
                            "highlight": [said],         # the full form, not "chief" and "minister" anywhere
                            "reason": f"{e['abbr']} = {e['full']} → {said} ({f['kind']})"})
            return {"results": out, "warnings": warnings, "info": info,
                    "took_ms": round(1000 * (time.time() - t0))}
        req, warnings = prepared.result() if prepared is not None else self._rest_slots(ff["rest"])
        exprs = [_or([_lex(w) for w in s.words]) for s in req]
        # A word of one or two letters beside it is anything: "up cm" paired
        # chief minister with every English "up" (11 -> 659 Exact) and उप
        # मुख्यमंत्री (deputy CM). Such a query keeps what it found before.
        if not req or not all(exprs) or any(s.latin and len(s.token) <= 2 for s in req):
            return {"results": [], "warnings": warnings, "info": info, "took_ms": round(1000 * (time.time() - t0))}
        rows, _total = self._fetch("(" + expr + ") & " + " & ".join("(" + x + ")" for x in exprs),
                                   CAP["all"], restrict, filters)
        scored, parsed = self._score_rows(rows, req)
        at = ff.get("at", "start")
        for r in scored:
            if r["band"] not in ("exact", "close"):
                continue                     # the other words are not said (together) here
            pos = parsed[r["id"]]
            spans = FullForms.spans(pos, forms)
            if not spans:
                continue
            # Exact / Close only as the phrase typed, touching and in order: "CM
            # yogi" is मुख्यमंत्री योगी, chief minister Yogi (user, 2026-10-05:
            # "CM yogi complete exact matching and its translation"). Anything
            # looser -- a word between, the other order -- is Distant.
            first = pos.get(r["matched"][0]["word"], ())
            last = pos.get(r["matched"][-1]["word"], ())
            touching = [s for s in spans
                        if (at != "end" and s[4] + 1 in first) or (at != "start" and s[3] - 1 in last)]
            e, f, words, _a, _b = (touching or spans)[0]
            said = " ".join(words)
            entry = {"slot": name, "word": said, "kind": f"full form of {e['abbr']}: {e['full']}", "score": 1.0}
            out.append(dict(r, band=r["band"] if touching else "distant",
                            matched=r["matched"] + [entry] if at == "end" else [entry] + r["matched"],
                            highlight=list(dict.fromkeys([said] + r["highlight"])),
                            reason=f"{e['abbr']} = {e['full']} → {said} ({f['kind']}) + " + r["reason"]
                                   + ("" if touching else " [words apart]")))
        return {"results": out, "warnings": warnings, "info": info, "took_ms": round(1000 * (time.time() - t0))}

    def _initials(self, query):
        """(letters, rest) when a Latin query STARTS with initials and goes on
        with words: two or more single letters (D K Joshi, D.K. Joshi) or one
        2-3 letter abbreviation (DK, RK, CM -- typed in capitals, without a
        vowel, or written in capitals by the English channels, the same test
        understand() uses). Else None."""
        toks = _TOKEN.findall(unicodedata.normalize("NFC", query or ""))
        if len(toks) < 2 or not all(t.isascii() and t.isalpha() for t in toks):
            return None
        i = 0
        while i < len(toks) and len(toks[i]) == 1:
            i += 1
        if 2 <= i <= ACRONYM_MAX:
            letters = "".join(toks[:i]).lower()
        elif i == 0 and len(toks[0]) in (2, 3) and self._acronym_token(toks[0]):
            letters, i = toks[0].lower(), 1
        else:
            return None
        rest = toks[i:]
        if not rest or any(len(t) < 3 or t.lower() in STOP for t in rest):
            return None
        return letters, " ".join(rest)

    def _acronym_token(self, tok):
        if tok.isupper() or not re.search(r"[aeiouy]", tok, re.I):
            return True
        with self.conn() as con:
            cur = con.cursor()
            cur.execute("SELECT cap_n, upper_ratio FROM search_vocab WHERE term = %s", (tok.lower(),))
            row = cur.fetchone()
        return bool(row) and (row[0] or 0) >= 5 and (row[1] or 0.0) >= ACRONYM_UPPER_RATIO

    def _search_initials(self, letters, rest, restrict=None, filters=None, prepared=None):
        """Segments where `letters` are written as letters -- joined, spaced or
        dotted, in any script (_acronym_forms) -- immediately before a spelling
        of `rest`, its band being how well `rest` matched. The ASR writes DK
        Joshi as डी के जोशी / डीके जोशी (Hindi), ડી કે જોશી (Gujarati), DK Joshi
        (English); the typed query matched only the last. Also the letters
        written onto the word in English (RKPuram, MKSTALIN), as Exact.

        One query: the letter forms AND every word of `rest`, through the GIN
        index, then the adjacency is checked in the text."""
        t0 = time.time()
        req, warnings = prepared.result() if prepared is not None else self._rest_slots(rest)
        empty = {"results": [], "warnings": warnings, "took_ms": round(1000 * (time.time() - t0))}
        if not req:
            return empty
        exprs = [_or([_lex(w) for w in s.words]) for s in req]
        if not all(exprs):
            return empty
        l_expr, pats, _n = self._acronym_forms(letters)
        expr = "(" + l_expr + ") & " + " & ".join("(" + e + ")" for e in exprs)
        glued = letters + req[0].token if req[0].latin and len(req) == 1 else None
        if glued and self._written(glued):
            expr = "(" + expr + ") | " + _lex(glued)
        else:
            glued = None
        rows, _total = self._fetch(expr, CAP["all"], restrict, filters)
        if not rows:
            return empty
        scored, parsed = self._score_rows(rows, req)   # same rows as _score_all, faster for one or two slots
        name, out = letters.upper(), []
        for r in scored:
            text, span = r["text"], None
            if glued and glued in parsed.get(r["id"], {}):
                span, band = glued, "exact"
            elif r["band"] in ("exact", "close"):
                words = {m["word"].lower() for m in r["matched"]} | {w.lower() for w in r["highlight"]}
                for pat in pats:
                    for m in pat.finditer(text):
                        nxt = re.match(r"[\s.\-]*([\wऀ-෿‌‍]+)", text[m.end():])
                        if _word_edge(text, m.start(), m.end()) and nxt and nxt.group(1).lower() in words:
                            span = m.group(0).strip(" .-/'’")
                            break
                    if span:
                        break
                band = r["band"]
            if not span:
                continue
            out.append(dict(r, band=band,
                            matched=[{"slot": name, "word": span, "kind": "letters", "score": 1.0,
                                      "letters": name}] + r["matched"],
                            highlight=[span] + [w for w in r["highlight"] if w != span],
                            reason=f"{name} → {span} (letters) + " + r["reason"]))
        return {"results": out, "warnings": warnings, "took_ms": round(1000 * (time.time() - t0))}

    def _search_spacings(self, query, restrict=None, limit=None, filters=None):
        """The query as typed, plus its alternative spacings. From an
        alternative only Exact and Close matches are kept -- all its words,
        together -- so a split can never add "prakash" on its own. And by SOUND
        only: translated, "som nath" found किसी दिन and "luck now" found अब."""
        alts = self.segmentations(query)
        if not alts:
            return self._search_one(query, restrict, limit, filters)
        with ThreadPoolExecutor(1 + len(alts)) as ex:
            futs = [ex.submit(self._search_one, query, restrict, None, filters)]
            futs += [ex.submit(self._search_one, q, restrict, None, filters, True) for q in alts]
            base, *others = [f.result() for f in futs]
        order = {b: i for i, b in enumerate(BANDS)}
        by_id = {r["id"]: r for r in base["results"]}
        n_typed = len(_TOKEN.findall(query))
        typed = phoneme.readings("".join(_TOKEN.findall(query.lower())))
        for alt, res in zip(alts, others):
            base["warnings"] = list(dict.fromkeys(base["warnings"] + res["warnings"]))
            split = len(_TOKEN.findall(alt)) > n_typed
            # A join taken because the transcripts WRITE the joined word (not
            # because its sound is an Indic word) gets the split's check too:
            # without it the joined word's sound-alikes filled Close -- "sun
            # pharma" +2,161 (फार्मा, ಸಂಪರ್ಕ), "power grid" +207 ప్రకృతి.
            checked = split or not self._sound_join([t.lower() for t in _TOKEN.findall(query)])
            for r in res["results"]:
                if r["band"] not in ("exact", "close"):
                    continue
                # A split's Close is kept only when its words, read together,
                # are the typed word: चन्द्र प्रकाश 0.99 for "chandraprakash".
                # Each half's sound-alikes side by side are not: बाकी स्थान
                # 0.88 for "pakistan", चंद्रबाबू प्रकाशम 0.76.
                if checked and r["band"] == "close" and self._joined_score(r, alt, typed) < SPLIT_CLOSE_JOINED:
                    continue
                r = dict(r, reason=r["reason"] + f" [as \u201c{alt}\u201d]")
                cur = by_id.get(r["id"])
                if cur is None or (order[r["band"]], -r["score"]) < (order[cur["band"]], -cur["score"]):
                    by_id[r["id"]] = r
        results = sorted(by_id.values(), key=lambda r: (order[r["band"]], -r["score"], -r["id"]))
        counts = collections.Counter(r["band"] for r in results)
        base.update(results=results[:limit] if limit else results, total=len(results),
                    counts={b: counts.get(b, 0) for b in BANDS}, alternatives=alts,
                    took_ms=max(o["took_ms"] for o in [base] + others))
        return base

    @staticmethod
    def _joined_score(r, alt, typed):
        first = {}
        for m in r.get("matched", []):
            first.setdefault(m["slot"], m["word"])
        ph = phoneme.phones("".join(first.get(t, "") for t in _TOKEN.findall(alt)))
        return max((phoneme.score(q, ph) for q in typed), default=0.0) if ph else 0.0

    def _search_one(self, query, restrict=None, limit=None, filters=None, sound_only=False):
        t0 = time.time()
        timing = {}
        qvec, sem_ex = None, None
        if self.sem is not None:
            import semantic_index
            sem_ex = ThreadPoolExecutor(1)
            qfut = sem_ex.submit(lambda: semantic_index.encode([query])[0])
        slots, phrases, warnings = self.understand(query, sound_only)
        timing["understand"] = time.time() - t0
        req = [s for s in slots if not s.optional]
        if not req:
            return {"query": query, "results": [], "counts": {}, "warnings": warnings or ["nothing to search"]}
        t1 = time.time()
        with ThreadPoolExecutor(min(4, len(req))) as ex:
            list(ex.map(lambda s: self._slot_words_con(s), req))
        timing["words"] = time.time() - t1
        slot_expr = [_or([_lex(w) for w in s.words]) for s in req]
        phrase_exprs = []
        for form, conf, kind in phrases:
            toks = _TOKEN.findall(form.lower() if phoneme.script_of(form) == "latin" else form)
            if toks:
                phrase_exprs.append("(" + " <-> ".join(_lex(t) for t in toks) + ")")
        t2 = time.time()
        rows, matched_total = {}, {}
        if True:
            plans = []
            if len(req) == 1:
                if slot_expr[0]:
                    plans.append(("single", slot_expr[0]))
            else:
                if all(slot_expr):
                    tiny = any(len(s.token) <= 2 and s.latin for s in req)   # "gen z": z must touch gen
                    if tiny:
                        plans.append(("phrase", "(" + " <-> ".join(slot_expr) + ")"))
                    else:
                        # One AND query; adjacency is judged in the rerank from
                        # tsvector positions. A tsquery phrase makes Postgres
                        # re-read every row holding both words: "stock market"
                        # spent 9.6 s per gap size on that, 34 s in all.
                        plans.append(("all", "(" + " & ".join(slot_expr) + ")"))
                for s, e in zip(req, slot_expr):
                    if e and self._distinctive(s):
                        plans.append(("partial", e))
            if phrase_exprs:
                plans.append(("phrase_variant", _or(phrase_exprs)))
            with ThreadPoolExecutor(max(1, min(6, len(plans)))) as ex:
                fetched = list(ex.map(lambda p: self._fetch(p[1], CAP.get(p[0], 3000), restrict, filters), plans))
            for (level, _e), (frows, total) in zip(plans, fetched):
                matched_total[level] = matched_total.get(level, 0) + total
                for row in frows:
                    if row[0] not in rows:
                        rows[row[0]] = (row, level)
        timing["segments"] = time.time() - t2
        t3 = time.time()
        sem_hits = []
        if sem_ex is not None:
            try:
                qvec = qfut.result()
                # Semantic-only results only for WORD queries. Measured on the
                # pool: for names the spelled+sounded channels miss 0-1 real
                # mentions per query and every semantic addition was noise
                # (trump 0/1,050); for "stock market" it is the only way to
                # reach निफ्टी/सेंसेक्स.
                concept = not any((s.name_like and s.latin) or s.acronym for s in req)
                if concept:
                    sem_hits = [(i, c) for i, c in self.sem.search(qvec, SEM_K, restrict) if c >= SEM_MIN]
                extra = [i for i, _c in sem_hits if i not in rows]
                if extra:
                    with self.conn() as con:
                        cur = con.cursor()
                        cur.execute("SELECT s.id, s.text, s.tsv::text, s.start_sec, sl.language, sl.channel_slug, "
                                    "sl.air_time FROM segments s JOIN slots sl ON sl.id = s.slot_id "
                                    "WHERE s.id = ANY(%s)", (extra,))
                        for row in cur.fetchall():
                            rows[row[0]] = (row, "semantic")
            except Exception as e:
                warnings.append(f"semantic channel unavailable: {str(e)[:100]}")
            finally:
                sem_ex.shutdown(wait=False)
        timing["semantic"] = time.time() - t2 - timing.get("segments", 0)
        results, parsed = self._score_all(rows, req)
        self._context(results, parsed, req)
        if qvec is not None:
            sims = self.sem.similarity(qvec, [r["id"] for r in results])
            for r in results:
                c = sims.get(r["id"], 0.0)
                r["cosine"] = round(c, 3)
                r["scores"]["semantic"] = round(min(1.0, max(0.0, (c - 0.3) / 0.4)), 3)
                r["score"] = round(sum(WEIGHTS[k] * v for k, v in r["scores"].items()), 4)
                if r["band"] == "distant" and not r["matched"] and c >= SEM_MIN and sem_hits:
                    r["band"], r["reason"] = "related", f"semantic (cosine {c:.2f})"
        order = {b: i for i, b in enumerate(BANDS)}
        results.sort(key=lambda r: (order[r["band"]], -r["score"], -r["id"]))
        timing["rerank"] = time.time() - t3
        counts = collections.Counter(r["band"] for r in results)
        return {"query": query, "took_ms": round(1000 * (time.time() - t0)),
                "timing_ms": {k: round(1000 * v) for k, v in timing.items()},
                "warnings": warnings, "total": len(results), "matched_by_plan": matched_total,
                "semantic": self.sem is not None,
                "counts": {b: counts.get(b, 0) for b in BANDS},
                "understanding": [{"token": s.token, "optional": s.optional, "did_you_mean": s.corrected,
                                   "name_like": s.name_like, "acronym": s.acronym,
                                   "forms": sorted(s.forms, key=lambda f: -s.forms[f][0])[:12],
                                   "words": [{"word": w, **{k: v for k, v in i.items() if k in ("kind", "score", "doc")}}
                                             for w, i in list(s.words.items())[:25]],
                                   "n_words": len(s.words)} for s in slots],
                "phrase_variants": [p[0] for p in phrases][:20],
                "results": results[:limit] if limit else results}

    def _context(self, results, parsed, req):
        """Pseudo-relevance feedback: the distinctive vocabulary of the Exact
        results is the query's context, and every result gets its overlap with
        it as half of context_score (the other half is phrase adjacency)."""
        exact = [r for r in results if r["band"] == "exact"]
        exact.sort(key=lambda r: -r["score"])
        exact = exact[:500]
        if len(exact) < CTX_MIN_EXACT:
            return
        own = set()
        for s in req:
            own.update(s.words)
        df = collections.Counter()
        for r in exact:
            df.update(l for l in parsed[r["id"]] if l not in own and len(l) > 1)
        cand = [l for l, n in df.most_common(4000) if n >= 2]
        with self.conn() as con:
            cur = con.cursor()
            cur.execute("SELECT term, doc FROM segments_vocab WHERE term = ANY(%s)", (cand,))
            doc = dict(cur.fetchall())
        N = self.n_segments
        w = {l: (df[l] / len(exact)) * math.log(N / (1 + doc.get(l, 1))) for l in cand}
        prof = dict(sorted(w.items(), key=lambda kv: -kv[1])[:CTX_PROFILE_SIZE])
        norm = sum(sorted(prof.values(), reverse=True)[:40]) or 1.0
        for r in results:
            c = min(1.0, sum(prof.get(l, 0.0) for l in parsed[r["id"]]) / norm)
            r["context"] = round(c, 3)
            r["scores"]["context"] = round(0.5 * r["phrase_context"] + 0.5 * c, 3)
            r["score"] = round(sum(WEIGHTS[k] * v for k, v in r["scores"].items()), 4)
            # A ranking signal only. Measured 2026-09-23 as a band GATE it cut
            # Close precision 51.7% -> 37.7%: the cross-language matches that
            # live in Close (Marathi inflections, Telugu spellings) share no
            # WORDS with a mostly Hindi/English Exact profile. Judging them
            # across languages is the semantic channel's job.

    def _slot_words_con(self, slot):
        with self.conn() as con:
            return self.slot_words(slot, con)

    def _distinctive(self, slot):
        """May this slot retrieve on its own? Not a short or everyday word."""
        if slot.optional or (slot.latin and len(slot.token) < 4) or not slot.words:
            return False
        if slot.latin and not slot.name_like:
            return False                    # "operation" alone is not "operation sindoor"
        strong = [w for w in slot.words.values() if w["exactness"] >= 0.85 or w["phoneme"] >= 0.88]
        if not strong:
            return False
        top_doc = max(w["doc"] for w in strong)
        return top_doc <= PARTIAL_MAX_SHARE * self.n_segments


_engine = None
_engine_lock = threading.Lock()


def engine():
    global _engine
    with _engine_lock:
        if _engine is None:
            _engine = Engine()
        return _engine


if __name__ == "__main__":
    import json
    import sys
    e = engine()
    for q in sys.argv[1:]:
        r = e.search(q, limit=8)
        print(f"\n=== {q!r}  {r['took_ms']} ms  {r['timing_ms']}  counts {r['counts']}  warnings {r['warnings']}")
        for s in r["understanding"]:
            print(f"  slot {s['token']!r}: {s['n_words']} words: " +
                  ", ".join(f"{w['word']}({w['kind'][:5]},{w['score']})" for w in s["words"][:14]))
        for x in r["results"]:
            print(f"  [{x['band']:7}] {x['score']:.3f} {x['language']:8} {x['reason'][:90]} | {x['text'][:80]}")
