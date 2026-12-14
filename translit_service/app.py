"""IndicXlit transliteration microservice.

Runs in its OWN venv (translit_service/.venv) because IndicXlit's fairseq
dependency is incompatible with the main app's torch/NeMo stack.

  GET /transliterate?word=<english>&topk=8
    -> {"hindi": [...], "kannada": [...], "tamil": [...], "telugu": [...]}
  GET /romanize?word=<indic>&word=<indic>&lang=hi&topk=4
    -> {"roman": {"<indic>": ["modi", ...]}}
  GET /health
    -> {"ok": true, "loaded": bool}

The en->indic XlitEngine is loaded once at startup (takes ~30-60 s + a
one-time model download) and kept warm, so keyword creation is interactive.
The indic->en direction is a SEPARATE checkpoint and is loaded lazily on the
first /romanize call — only the Search and Reports pages read it, so a box
that never opens them never pays the ~120 MB download or the RAM.
"""
import difflib
import itertools
import os
import sys
import threading
import unicodedata

from flask import Flask, jsonify, request

# Letter-name tables live in the repo root, shared with the fallback path.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from translit_letters import (LETTER_NAMES, LETTER_SPELLINGS, WORD_FORMS,
                              acronym_forms,
                              has_letter_names, initialisms, is_acronym,
                              number_words)

# IndicXlit code -> the pipeline's language name. Note 'gom': IndicXlit calls
# Konkani gom, the ASR checkpoint calls it kok. Dogri and Santali are absent
# because IndicXlit has no model for them — those two transcribe and search in
# their own script, but a roman query cannot reach them.
#
# GENERATED from the repo's languages.py, not hand-maintained. This service
# runs in its own venv and cannot import repo modules (they pull in
# torch/NeMo), so to refresh after a language change run:
#   python -c "import languages; print(languages.SERVICE_LANGS)"
#   python -c "import languages; print(languages.SERVICE_RANGES)"
LANGS = {'as': 'assamese', 'bn': 'bengali', 'brx': 'bodo', 'gu': 'gujarati',
         'hi': 'hindi', 'kn': 'kannada', 'ks': 'kashmiri', 'gom': 'konkani',
         'mai': 'maithili', 'ml': 'malayalam', 'mni': 'manipuri',
         'mr': 'marathi', 'ne': 'nepali', 'or': 'odia', 'pa': 'punjabi',
         'sa': 'sanskrit', 'ta': 'tamil', 'te': 'telugu', 'ur': 'urdu'}
# Duplicated from transliterate.is_clean_script: filtering here stops junk
# before it is ever cached. Several codes share a range on purpose — nine of
# these languages are written in Devanagari.
CODE_RANGES = {'as': (0x0980, 0x09FF), 'bn': (0x0980, 0x09FF),
               'brx': (0x0900, 0x097F), 'gu': (0x0A80, 0x0AFF),
               'hi': (0x0900, 0x097F), 'kn': (0x0C80, 0x0CFF),
               'ks': (0x0600, 0x06FF), 'gom': (0x0900, 0x097F),
               'mai': (0x0900, 0x097F), 'ml': (0x0D00, 0x0D7F),
               'mni': (0xABC0, 0xABFF), 'mr': (0x0900, 0x097F),
               'ne': (0x0900, 0x097F), 'or': (0x0B00, 0x0B7F),
               'pa': (0x0A00, 0x0A7F), 'sa': (0x0900, 0x097F),
               'ta': (0x0B80, 0x0BFF), 'te': (0x0C00, 0x0C7F),
               'ur': (0x0600, 0x06FF)}
PORT = int(os.environ.get("TRANSLIT_PORT", "5004"))     # extra copies on other ports: hybrid_search TRANSLIT_SERVICE_URLS
# Dictionary rescoring re-ranks beam candidates but holds ~4 GB of word
# dictionaries in RAM. Off by default; set TRANSLIT_RESCORE=1 to enable.
RESCORE = os.environ.get("TRANSLIT_RESCORE", "0") == "1"

# THE ceiling on how many spellings a word can ever have. fairseq requires
# nbest <= beam and XlitEngine fixes `beam` at construction ("TODO: Ability to
# pass beam_width dynamically"), so translit_word(topk=N) silently returns
# min(N, beam_width) — a caller asking for 20 with a beam of 10 gets 10 and no
# error. Raising the client's topk alone therefore bought nothing; this is the
# number that had to move.
#
# Measured on this GPU, decode is dominated by model load and sequence length,
# not by beam: 10/20/40 all run ~105-120 ms per word. Depth is close to free,
# which is why the default is now 20 rather than the library's 4.
#
# Twenty, not forty. Scored against this corpus's own vocabulary over 41 real
# search terms, beam 20 reaches 60,106 segments against beam 10's 55,740 (+8%)
# and finds 33 more spellings the ASR genuinely produced (रिजर्व बँक, यूनिकॉन,
# लक्षरी). Forty adds 77 more and pays for them: precision of "spelling exists
# in corpus" falls 12.3% -> 9.4%, and the deep ranks are increasingly words
# that exist but mean something else ("crore" -> क्रूर, "startup" -> स्टार्ट).
# Those land in the DISTANT band rather than at the top of the page, so they
# are survivable, not free. Raise it here if recall matters more than the
# length of the distant band.
BEAM_WIDTH = int(os.environ.get("TRANSLIT_BEAM", "20"))

app = Flask(__name__)
_engine = None
_engine_err = None
_lock = threading.Lock()

_rom_engine = None
_rom_engine_err = None
_rom_lock = threading.Lock()

# Letter names derived from the model for languages translit_letters has no
# hand-written table for, keyed by language. Twenty-six beam calls the first
# time a language sees an acronym, then free.
_letter_names = {}
_letter_lock = threading.Lock()

# Verified readings, keyed by (token, code, topk, min_score). Verification
# costs one en->indic beam per candidate — four times the work of the reading
# itself — and the same names recur across every page of results.
_rom_cache = {}
_rom_cache_lock = threading.Lock()


def get_engine():
    global _engine, _engine_err
    with _lock:
        if _engine is None and _engine_err is None:
            try:
                from ai4bharat.transliteration import XlitEngine
                try:
                    _engine = XlitEngine(list(LANGS.keys()),
                                         beam_width=BEAM_WIDTH, rescore=RESCORE)
                except Exception:
                    # rescoring dictionaries can fail to load — degrade
                    _engine = XlitEngine(list(LANGS.keys()),
                                         beam_width=BEAM_WIDTH, rescore=False)
            except Exception as e:
                _engine_err = str(e)
        if _engine is None:
            raise RuntimeError(_engine_err or "engine failed to load")
        return _engine


def get_rom_engine():
    """The indic->en engine, loaded on first use.

    A different checkpoint from the en->indic one above and it takes no
    language list: one multilingual model covers every script, and the source
    language is passed per word. Rescoring is off unconditionally — its
    dictionaries are gigabytes and this direction only ever renders a handful
    of words for a page of results.
    """
    global _rom_engine, _rom_engine_err
    with _rom_lock:
        if _rom_engine is None and _rom_engine_err is None:
            try:
                from ai4bharat.transliteration import XlitEngine
                _rom_engine = XlitEngine(beam_width=6, rescore=False,
                                         src_script_type="indic")
            except Exception as e:
                _rom_engine_err = str(e)
        if _rom_engine is None:
            raise RuntimeError(_rom_engine_err or "engine failed to load")
        return _rom_engine


def _strip_joiners(s):
    """Remove zero-width (non-)joiners.

    IndicXlit appends a ZWNJ after final consonants in several scripts
    (சர்க்கார்‌). ASR text never contains them, and _is_clean rightly
    treats U+200C as out-of-script — so without this every Tamil, Telugu and
    Kannada beam candidate was discarded and those languages returned []
    for ordinary words. Acronyms hid it: they skip the beam entirely.
    Mirrors transliterate._strip_joiners, which strips before its own check.
    """
    return s.replace("‌", "").replace("‍", "").strip()


def _is_clean(s, code):
    """Reject beam output that cannot be spelled in the requested script.

    On short or out-of-vocabulary input the beam emits strings that start
    with a combining mark (ोल, ंगा — they render as a dotted circle, having
    no base consonant) and strings contaminated by the joint output vocab's
    other scripts (ಪಿಎಫ್এನ್ carries Bengali এ). Neither can appear in ASR
    text, so both are pure noise downstream."""
    lo, hi = CODE_RANGES[code]
    if not s or unicodedata.category(s[0])[0] != "L":
        return False
    return all(ch == " " or lo <= ord(ch) <= hi for ch in s)


def _candidates(engine, word, code, topk):
    """Normalise the various shapes XlitEngine can return."""
    res = engine.translit_word(word, lang_code=code, topk=topk)
    if isinstance(res, dict):
        res = res.get(code, [])
    out = (_strip_joiners(c) for c in (res or []) if c)
    return [c for c in out if c and _is_clean(c, code)]


def _derived_letter_names(engine, lang, code):
    """{letter: [spelling, ...]} for a language with no hand-written table.

    The letter names are not translated — they are TRANSLITERATED: "en" is
    said the same in every one of these languages, so spelling it in the local
    script is exactly what the beam is for. Two candidates per letter, because
    broadcasts vary the vowel length of a letter name and the second candidate
    is usually the other length (Kannada d -> ಡೀ / ಡಿ).

    Validated against the four hand-written tables: 96% of Hindi letter names
    and 75% overall come back in the top four candidates, and the misses are
    vowel-length alternates that phon() folding and the fuzzy search tier
    already bridge. So this is the fallback, never the override — a language
    with a real table keeps it.

    The whole beam is kept, and the two consumers take different slices of it.
    SPELLING an initialism wants few alternates or the cross-product of the
    letters drowns the good combination; READING one wants all of them,
    because any single alternate matching the text is a hit. Gujarati is the
    case that settled it — "en" comes back ઇએન, ઈએન, એન, and the ASR writes
    the third.
    """
    with _letter_lock:
        cached = _letter_names.get(lang)
    if cached is not None:
        return cached
    table = {}
    for ch, spelling in LETTER_SPELLINGS.items():
        try:
            cands = _candidates(engine, spelling, code, DERIVED_LETTER_BEAM)
        except Exception:
            cands = []
        if cands:
            table[ch] = cands
    with _letter_lock:
        _letter_names[lang] = table
    return table


def _letter_reverse(lang, code):
    """{native letter name: latin letter} — the inverse of the table used to
    spell an initialism, so a spelled-out one can be read back.

    Fetches the en->indic engine itself rather than taking one: the only
    caller is on the ROMANIZE path and holds the indic->en engine, which would
    read "ay" as Gujarati text and derive nonsense for every language without
    a hand-written table.
    """
    if has_letter_names(lang):
        table = LETTER_NAMES.get(lang)
    else:
        try:
            table = _derived_letter_names(get_engine(), lang, code)
        except Exception:
            return {}
    out = {}
    for ch, names in (table or {}).items():
        for name in names:
            out.setdefault(_strip_joiners(name), ch)
    return out


# How many beam candidates to derive per letter, and how many of them to use
# when SPELLING an acronym (reading one uses them all — see
# _derived_letter_names).
DERIVED_LETTER_BEAM = 6
SPELL_LETTER_ALTERNATES = 2

# An initialism has to be at least two letters before it is read as one. A
# LONE letter name is far more often an ordinary word — Hindi जी is the
# honorific "ji" in ten thousand segments and the letter G in almost none —
# and reading it as a letter would be wrong nearly every time.
MIN_ACRONYM_LETTERS = 2


def _acronym_reading(word, lang, code):
    """'एन डी एफ' -> 'NDF', 'एनडीएफ' -> 'NDF', or None.

    The beam cannot do this. Asked to romanize एन it answers "ainn", because
    two characters carry almost no signal and it is guessing at a word; the
    round-trip check then rejects even that, since one extra character in a
    two-character string costs 20-30% similarity. But a run of letter NAMES is
    not a word at all — it is an initialism, and its reading is exact and
    needs no model. This is what search puts on screen for an acronym query,
    so it is the reading that has to be right.

    Both spacings are handled because the ASR writes both.
    """
    rev = _letter_reverse(lang, code)
    if not rev:
        return None
    tokens = word.split()
    if len(tokens) > 1:
        letters = [rev.get(t) for t in tokens]
        if all(letters) and len(letters) >= MIN_ACRONYM_LETTERS:
            return "".join(letters).upper()
        return None
    # One token: it may be the same initialism written closed up. Longest
    # name first so एन is not matched where एनडी was meant.
    names = sorted(rev, key=len, reverse=True)
    rest, letters = tokens[0] if tokens else "", []
    while rest:
        for name in names:
            if rest.startswith(name):
                letters.append(rev[name])
                rest = rest[len(name):]
                break
        else:
            return None
    return ("".join(letters).upper()
            if len(letters) >= MIN_ACRONYM_LETTERS else None)


def _acronym_forms(engine, token, lang, code):
    """Initialism spellings in one language, whether or not it has a table."""
    if has_letter_names(lang):
        return acronym_forms(token, lang)
    derived = _derived_letter_names(engine, lang, code)
    return acronym_forms(token, lang,
                         names={ch: v[:SPELL_LETTER_ALTERNATES]
                                for ch, v in derived.items()})


@app.route("/health")
def health():
    return jsonify({"ok": True, "loaded": _engine is not None,
                    "error": _engine_err,
                    "romanize_loaded": _rom_engine is not None,
                    "romanize_error": _rom_engine_err})


def _fold(s):
    """Fold the marks that do not survive a round trip through roman.

    The nukta is the big one: ड़ and ड are one letter to the beam and two
    codepoints here, so a perfect reading would otherwise score as a near
    miss. NFD splits the composed forms so both spellings reduce to the same
    string.
    """
    return "".join(c for c in unicodedata.normalize("NFD", s.strip())
                   if c != "़")


def _edit_distance(a, b):
    """Levenshtein. Small enough to inline; the venv has no rapidfuzz and
    fairseq's dependency pins are not worth disturbing for one function."""
    if a == b:
        return 0
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1,
                           prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


# Below this length a percentage floor stops meaning anything: one extra
# character in a two-character word is a 20-30% penalty, so एफ ("ef") had NO
# reading that could clear 90 even though every candidate was one character
# away. Short sources are therefore judged on edit distance instead — the same
# allowance, for the same reason, that search_resolve.SHORT_TOKEN_LEN makes
# for short fuzzy-match tokens.
SHORT_WORD_LEN = 6
SHORT_WORD_MAX_EDITS = 1


def _verify_score(cand, word, code):
    """How well does a roman candidate write `word`, as a percentage.

    "Close to the Hindi word" cannot be measured between scripts, so the
    candidate is transliterated BACK with the en->indic engine and the
    comparison is made in the source script, where it means something:
    congress -> कांग्रेस scores 100 against कांग्रेस even though the two
    strings share no characters, while a beam artefact that reads nothing
    like the word comes back as a different word and scores low.
    """
    try:
        backs = _candidates(get_engine(), cand.lower(), code, 4)
    except Exception:
        return 0.0
    target = _fold(word)
    best = 0.0
    for b in backs:
        folded = _fold(b)
        score = difflib.SequenceMatcher(None, folded, target).ratio() * 100
        if (len(target) <= SHORT_WORD_LEN
                and _edit_distance(folded, target) <= SHORT_WORD_MAX_EDITS):
            score = max(score, 100.0)
        best = max(best, score)
    return best


def _token_readings(engine, tok, code, topk, min_score):
    """Roman readings of one native-script token, best first, verified."""
    key = (tok, code, topk, min_score)
    with _rom_cache_lock:
        if key in _rom_cache:
            return _rom_cache[key]
    try:
        res = engine.translit_word(tok, lang_code=code, topk=topk)
    except Exception:
        return []
    if isinstance(res, dict):
        res = res.get("en", [])
    cands = [c.strip() for c in (res or []) if c and c.strip()]
    cands = list(dict.fromkeys(cands))
    if min_score > 0:
        cands = [c for c in cands if _verify_score(c, tok, code) >= min_score]
    with _rom_cache_lock:
        _rom_cache[key] = cands
    return cands


def _roman_candidates(engine, word, code, topk, min_score):
    """Roman readings of ONE native-script word or phrase, best first.

    Phrases are romanized token by token and rejoined at the same beam rank,
    so rank 0 is every token's own best reading — the model takes single
    words, and feeding it a spaced string returns one garbled token.
    """
    tokens = word.split()
    if not tokens:
        return []
    # A spelled-out initialism reads exactly, so it goes first and the beam's
    # guesses follow it as alternates.
    acronym = _acronym_reading(word, LANGS.get(code, ""), code)
    per_tok = []
    for tok in tokens:
        # Already-roman tokens (an English word inside a code-switched
        # segment, a number) are their own reading — the model would only
        # respell them.
        if tok.isascii():
            per_tok.append([tok])
            continue
        cands = _token_readings(engine, tok, code, topk, min_score)
        # A token nothing can read sinks the phrase: half a reading
        # ("policy बाजार") is not a reading. An exact acronym reading is not
        # half of anything, so it survives on its own.
        if not cands:
            return [acronym] if acronym else []
        per_tok.append(cands)
    if len(per_tok) == 1:
        out = per_tok[0][:topk]
    else:
        out = [" ".join(p[min(i, len(p) - 1)] for p in per_tok)
               for i in range(topk)]
    return list(dict.fromkeys(([acronym] if acronym else []) + out))


@app.route("/romanize")
def romanize():
    """Native script -> roman, the reverse of /transliterate.

    Takes repeated `word` params so one call covers a whole page of results:
    the model is ~80 ms per word and the caller is a user-facing table.

    `min_score` (percent, 0 to disable) drops readings that do not transliterate
    back to something close to the word they claim to read — see _verify_score.
    """
    words = [w.strip() for w in request.args.getlist("word") if w.strip()]
    code = (request.args.get("lang") or "hi").strip()
    topk = min(max(int(request.args.get("topk", 4)), 1), 10)
    min_score = min(max(float(request.args.get("min_score", 0)), 0), 100)
    if not words:
        return jsonify({"error": "word required"}), 400
    try:
        engine = get_rom_engine()
    except RuntimeError as e:
        return jsonify({"error": f"engine unavailable: {e}"}), 503
    if code not in engine.all_supported_langs:
        return jsonify({"error": f"language `{code}` not supported"}), 400

    out = {}
    for w in dict.fromkeys(words):
        try:
            out[w] = _roman_candidates(engine, w, code, topk, min_score)
        except Exception as e:
            out[w] = []
            app.logger.warning("romanize %s/%s failed: %s", w, code, e)
    return jsonify({"roman": out, "lang": code, "min_score": min_score})


@app.route("/letters")
def letters():
    """{letter: [name in this script, ...]} — the table used to spell and to
    read initialisms.

    Published because SPELLING an acronym is a cross-product and READING one
    is not. A four-letter acronym has more plausible spellings than any
    variant list can carry, and the corpus writes exactly one of them —
    Odia NHAI is on air as ଏନ୍ଏଚ୍ଏଆଇ, a combination no capped generator
    reaches. Given this table the caller can walk its own vocabulary and find
    that word by reading it back, which is exact and costs no model call.
    """
    lang = (request.args.get("lang") or "").strip().lower()
    code = next((c for c, l in LANGS.items() if l == lang), None)
    if not code:
        return jsonify({"error": f"unknown language `{lang}`"}), 400
    if has_letter_names(lang):
        return jsonify({"letters": LETTER_NAMES[lang], "lang": lang,
                        "source": "table"})
    try:
        engine = get_engine()
    except RuntimeError as e:
        return jsonify({"error": f"engine unavailable: {e}"}), 503
    return jsonify({"letters": _derived_letter_names(engine, lang, code),
                    "lang": lang, "source": "derived"})


# Ceiling on the cross-product a multi-word term may build before ranking.
# Every combination is a tuple to allocate and sort, and only topk of them
# survive; 4096 keeps that under a few milliseconds for any term length while
# leaving a two-word term the whole beam.
COMBO_BUDGET = int(os.environ.get("TRANSLIT_COMBO_BUDGET", "4096"))


def _combo_depth(n_tokens):
    """Candidates per token so that depth ** n_tokens stays under budget.

    Two tokens get the full beam (20**2 = 400), three get 16, four get 8 —
    the deep candidates of a four-word phrase are noise on every word at once
    anyway, and the combination that needs them is not one anybody types.
    """
    depth = BEAM_WIDTH
    while depth > 1 and depth ** max(n_tokens, 1) > COMBO_BUDGET:
        depth -= 1
    return depth


# --------------------------------------------------------------- word splits
# IndicXlit cannot emit a space: asked for "penthouse" it returns पेंटहाउस and
# never पेंट हाउस, however deep the beam goes. The corpus writes the split form
# far more often — पेंट/हाउस occur in 236/2500 segments against पेंटहाउस's 2 —
# so a single typed token has to be offered to the beam as a PHRASE too.
#
# The reverse direction already worked: a two-token input cross-combines and
# then re-spaces its top hits, so "pent house" already yields पेंटहाउस. Only
# one-token -> split was missing.
#
# Nothing here knows the word "penthouse". Splits are generated positionally
# and ranked, and whatever the corpus does not contain dies at the vocabulary
# probe downstream — the same division of labour the rest of this file uses.
WORDLIST = os.environ.get("TRANSLIT_WORDLIST", "/usr/share/dict/american-english")
MIN_SPLIT_PART = 3      # "pe|nthouse" is noise; a real part is a syllable or more
MIN_SPLIT_LEN = 6       # below twice MIN_SPLIT_PART there is nothing to split
# Two, not four. Each split costs two beam decodes PER LANGUAGE (~110 ms each,
# 22 languages), so the difference between two splits and four is ~8 s of
# first-search latency for candidates that are, by construction, the ones the
# ranking already judged worse.
MAX_SPLIT_FORMS = 2
SPLIT_TOPK = 8

_words = None
_words_lock = threading.Lock()


def _wordset():
    """English words, for RANKING splits — never for gating them.

    A dictionary is the wrong authority for this corpus: "moneycontrol",
    "jansatta" and every brand name a broadcast says are absent from it, and
    gating on membership would refuse to split exactly the compounds worth
    splitting. So a known|known split sorts first and everything else still
    gets its turn. Missing or unreadable word list degrades to pure position
    ranking, which is why this never raises.
    """
    global _words
    with _words_lock:
        if _words is None:
            try:
                with open(WORDLIST, encoding="utf-8", errors="ignore") as f:
                    _words = {w.strip().lower() for w in f
                              if w.strip() and "'" not in w}
            except Exception:
                _words = set()
        return _words


def _split_forms(token):
    """[[left, right], ...] — plausible two-word readings of one typed token.

    Ranked by how many halves are real English words, then by balance, so
    "pent|house" beats "penth|ouse" and "pentho|use". One split point only:
    two-part compounds are the overwhelming case, and each extra point
    multiplies the beam work by the whole language list.
    """
    t = token.lower()
    if len(t) < MIN_SPLIT_LEN or not t.isalpha():
        return []
    words = _wordset()
    scored = []
    for i in range(MIN_SPLIT_PART, len(t) - MIN_SPLIT_PART + 1):
        left, right = t[:i], t[i:]
        known = (left in words) + (right in words)
        scored.append((-known, abs(len(left) - len(right)), [left, right]))
    scored.sort(key=lambda s: s[:2])
    return [s[2] for s in scored[:MAX_SPLIT_FORMS]]


def _token_candidates(engine, tok, lang, code, topk, memo):
    """Spellings of ONE token, memoised for this (word, language) pass —
    splits of the same word share substrings, and a beam decode is the
    expensive thing here."""
    key = (tok, topk)
    if key not in memo:
        if is_acronym(tok):
            cands = _acronym_forms(engine, tok, lang, code)
        else:
            cands = _candidates(engine, tok.lower(), code, topk)
            if not cands and number_words(tok):
                cands = [tok]
        memo[key] = cands
    return memo[key]


def _phrase_variants(per_tok, topk):
    """Per-token candidate lists -> ranked phrase spellings, spacings included.

    Cross-combine, best-ranked combinations first (sum of per-token ranks), so
    "PM Modi" yields both पीएम मोदी and पी एम मोदी near the top.

    The per-token depth is bounded by a budget on the PRODUCT, not by a fixed
    slice: a flat cap sized for topk=8 both throws away three quarters of a
    two-word term's candidates at a beam of 20 and lets a four-word one build
    160k combinations to sort. A budget spends the same effort either way.
    """
    if len(per_tok) == 1:
        return per_tok[0][:topk]
    per_tok = [p[:_combo_depth(len(per_tok))] for p in per_tok]
    combos = itertools.product(*[list(enumerate(p)) for p in per_tok])
    ranked = sorted(combos, key=lambda c: sum(i for i, _ in c))
    joined = (" ".join(v for _, v in c) for c in ranked)
    best = list(dict.fromkeys(joined))[:topk]
    # ASR sometimes writes compound names joined (आदित्य नाथ -> आदित्यनाथ), so
    # add every spacing variant of the top hits; and for two-word inputs also
    # the reversed order, since names get typed either way ("adityanath yogi"
    # must still catch "योगी आदित्यनाथ").
    extras = []
    for cand in best[:3]:
        parts = cand.split(" ")
        orders = [parts]
        if len(parts) == 2:
            orders.append([parts[1], parts[0]])
        for pr in orders:
            gaps = len(pr) - 1
            if 1 <= gaps <= 3:
                for mask in range(2 ** gaps):
                    s = pr[0]
                    for i, p in enumerate(pr[1:]):
                        s += ("" if (mask >> i) & 1 else " ") + p
                    extras.append(s)
    # No final slice. `best` is already topk and `extras` is bounded by
    # construction (3 candidates x 2 orders x 2^gaps), so a `[:topk + 12]`
    # would be that bound written a second time as a constant — and once topk
    # moved it would start cutting into the re-spacings instead, which is
    # exactly the class of variant this needs (पेंटहाउस next to पेंट हाउस).
    return list(dict.fromkeys(best + extras))


@app.route("/transliterate")
def transliterate():
    # Case is significant: ALL-CAPS tokens are initialisms (PM -> पीएम/पी एम);
    # everything else is lowercased before hitting the model.
    word = (request.args.get("word") or "").strip()
    # Bounded by the beam, not by a second hand-picked number: asking for more
    # than the engine can generate is not an error, it just yields the beam,
    # and a cap below it would silently narrow the answer the way the old
    # hardcoded 20 did once BEAM_WIDTH became configurable.
    topk = min(max(int(request.args.get("topk", BEAM_WIDTH)), 1), BEAM_WIDTH)
    # split=0 turns off one-token word splitting. The caller that needs this is
    # the one resolving a JOINED form: search turns "chief minister" into the
    # extra term "chiefminister" so a run-together transcript still matches,
    # and splitting that back apart just regenerates the term it came from —
    # at the price of two more beam decodes per language. Measured on this
    # box, that redundant work was 32 s of a 49 s cold search.
    do_split = request.args.get("split", "1") != "0"
    # initialisms=0 suppresses the derived-initialism extras — see
    # _spoken_extras. Absent, they are produced, which is what every caller
    # got before this existed.
    do_ini = request.args.get("initialisms", "1") != "0"
    # `langs` restricts the decode to the languages the CALLER can use, as a
    # comma-separated list of the names this endpoint keys its answer by
    # ("hindi,marathi,telugu"). Absent, every language is decoded, which is
    # what every caller got before this existed.
    #
    # Search is the caller that needs it. A beam pass costs ~110 ms per token
    # per language and this box decodes 19 of them, while the archive holds
    # eight with any real content — so Assamese, Bodo, Kashmiri, Konkani,
    # Manipuri, Malayalam, Nepali and Sanskrit spellings were generated,
    # ranked, and then thrown away by dashboard._present_languages(). The
    # filter was always there; it just ran after the work was paid for.
    #
    # An unknown or empty selection decodes EVERYTHING rather than nothing.
    # That mirrors the `or vmap` fallback on the dashboard side, and it is the
    # safe direction: a caller that names only languages this model cannot
    # write should get a slow answer, never an empty one.
    want = {s.strip().lower()
            for s in (request.args.get("langs") or "").split(",") if s.strip()}
    selected = {c: l for c, l in LANGS.items() if l in want} or LANGS
    if not word:
        return jsonify({"error": "word required"}), 400
    try:
        engine = get_engine()
    except RuntimeError as e:
        return jsonify({"error": f"engine unavailable: {e}"}), 503

    tokens = word.split()
    out = {}
    for code, lang in selected.items():
        try:
            # Beam decodes for this language, keyed by token: the splits of one
            # word overlap each other and the word itself.
            memo = {}
            per_tok = []
            for tok in tokens:
                if is_acronym(tok):
                    per_tok.append(_acronym_forms(engine, tok, lang, code))
                else:
                    cands = _candidates(engine, tok.lower(), code, topk)
                    if not cands and number_words(tok):
                        # a digit token the model can't handle must not
                        # silently empty the whole phrase
                        cands = [tok]
                    per_tok.append(cands)
            if any(not p for p in per_tok):
                out[lang] = _spoken_extras(engine, tokens, per_tok, lang,
                                           code, [], do_ini)
                continue
            out[lang] = _phrase_variants(per_tok, topk)
            out[lang] = _spoken_extras(engine, tokens, per_tok, lang, code,
                                       out[lang], do_ini)
            # A single typed token may be two words in the transcript
            # ("penthouse" -> पेंट हाउस). Appended last, so every spelling
            # that existed before this ran keeps its place and its rank.
            if do_split and len(tokens) == 1 and not is_acronym(tokens[0]):
                split_out = []
                for parts in _split_forms(tokens[0]):
                    p_tok = [_token_candidates(engine, p, lang, code,
                                               SPLIT_TOPK, memo)
                             for p in parts]
                    if all(p_tok):
                        split_out += _phrase_variants(p_tok, SPLIT_TOPK)
                out[lang] = list(dict.fromkeys(out[lang] + split_out))
        except Exception as e:
            out[lang] = []
            app.logger.warning("translit %s/%s failed: %s", word, code, e)
    return jsonify(out)


def _spoken_extras(engine, tokens, per_tok, lang, code, base,
                   do_initialisms=True):
    """Append spoken-form variants AFTER the beam output, so existing
    variants and their order never change (additive by construction):

    - WORD_FORMS lexicon: conventional spellings the beam systematically
      misses ("of" -> ऑफ, "oil" -> ऑयल), substituted per token position
      with every other token at its top-ranked form.
    - number words: digit tokens as ASR writes them ("200" -> दो सौ /
      टू हंड्रेड alongside the literal).
    - auto-initialisms: broadcasts speak the short form of long names
      (Memorandum of Understanding -> एमओयू, Reserve Bank of India ->
      आरबीआई) — derived generically, never per-keyword."""
    tops = [p[0] if p else None for p in per_tok]
    extras = []

    def _subs_for(tok):
        forms = list(WORD_FORMS.get(tok.lower(), {}).get(lang, []))
        nw = number_words(tok)
        if nw:
            # spoken English digits: lexicon spelling first (टू), beam as
            # fallback for words the lexicon doesn't carry
            en_parts = []
            for w in nw["en"].split():
                wf = WORD_FORMS.get(w, {}).get(lang, [])
                en_parts.append(wf or _candidates(engine, w, code, 2))
            if all(en_parts):
                forms.append(" ".join(p[0] for p in en_parts))
            if lang == "hindi":
                forms.append(nw["hindi"])
        return forms

    if all(t is not None for t in tops):
        all_sub, any_sub = [], False
        for ti, tok in enumerate(tokens):
            forms = _subs_for(tok)
            for f in forms:
                extras.append(" ".join(f if tj == ti else tops[tj]
                                       for tj in range(len(tokens))))
            all_sub.append(forms[0] if forms else tops[ti])
            any_sub = any_sub or bool(forms)
        # every substitutable token substituted at once (Strait of Hormuz
        # with ऑफ AND a number word both applied, etc.)
        if any_sub and len(tokens) > 2:
            extras.append(" ".join(all_sub))
    # Initialisms DERIVED from the phrase's initials, e.g. "Memorandum of
    # Understanding" -> MOU, because broadcasts speak the short form. Opt-out,
    # because this service cannot tell an organisation (abbreviated on air)
    # from a person's name (never abbreviated): "Rabiola Alam choudhury" -> RAC
    # put आर ए सी (79 segments) and आरएसी (24) in front of the one segment
    # about the person. The caller that can judge is search, which asks the
    # CORPUS whether the initialism is said near the term (dashboard.
    # _acronym_spellings) and passes initialisms=0 here so it is not handed a
    # second, ungated copy of the same guess.
    if do_initialisms:
        for ini in initialisms(tokens):
            extras.extend(_acronym_forms(engine, ini, lang, code))
    return list(dict.fromkeys(base + extras))


if __name__ == "__main__":
    # Warm the engine before accepting traffic so the first keyword
    # creation doesn't hit a cold 60 s load.
    threading.Thread(target=lambda: get_engine(), daemon=True).start()
    app.run(host="0.0.0.0", port=PORT, threaded=True)
