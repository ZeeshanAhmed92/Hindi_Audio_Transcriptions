"""English -> Indic TRANSLATION variants (the meaning, not the sound).

Client for the IndicTrans2 microservice (translate_service/, its own venv on
:5008). Returns {language: [translated form, ...]} — the translation, plus its
head noun when a one-word query came back as a clause (see _headword there).

This is the second of the two variant sources search expands a keyword into:

    keyword ─┬─ transliterate.py  how it SOUNDS   ("प्राइम मिनिस्टर")
             └─ translate.py      what it MEANS   ("प्रधानमंत्री")

Both are merged by transliterate.variants_for and go through the same
postprocessing, so nothing downstream needs to know which source a spelling
came from.

There is NO offline fallback, unlike transliterate's rule-based path. A rule
can spell a sound without a model; nothing can translate without one. When the
service is down this returns {} and search proceeds on transliteration alone —
exactly the behaviour it had before this module existed.
"""
import os
import re
import threading
import time

import requests

import translit_cache

SERVICE_URL = os.environ.get("TRANSLATE_SERVICE_URL",
                             "http://127.0.0.1:5008").rstrip("/")

# Off by default. Translation ADDS a class of variant (concept phrases) and
# adds nothing for the proper nouns that dominate real queries, so it has to
# earn the precision it costs on this corpus before it becomes the default —
# see tools/score_translate_variants.py.
ENABLED = os.environ.get("TRANSLATE_VARIANTS", "0") == "1"

# Same circuit breaker as transliterate.py, for the same reason: without it a
# dead :5008 costs a full timeout PER UNCACHED TERM PER REQUEST, turning a
# feature that should degrade silently into a hung search page.
DOWN_FOR_SEC = float(os.environ.get("TRANSLATE_DOWN_FOR_SEC", "30"))
_down_until = 0.0

TIMEOUT = float(os.environ.get("TRANSLATE_TIMEOUT", "60"))

# Everything outside the cache key that changes the answer. The model name is
# in here because a different checkpoint is a different answer, not a fresher
# one — swapping it must miss the cache rather than serve the old one.
MODEL = os.environ.get("TRANSLATE_MODEL", "ai4bharat/indictrans2-en-indic-1B")

# GEN covers changes on the SERVICE side, which the params string cannot
# otherwise see — mirroring transliterate.GEN, and needed for the same reason:
# without a bump, terms cached before a service fix keep serving the old
# answer forever while new terms get the fixed one.
#   gen2: Gurmukhi ੜ nukta fixup + NFC in _tidy, 2026-08-14
#   gen3: _tidy space-stripping narrowed to viramas — gen2 ate the space in
#         every multi-word translation (आम आदमीपार्टी), 2026-08-14
#   gen4: narrowed again to ISOLATED viramas — gen3 still joined Dravidian
#         consonant-final words (ಆಮ್ ಆದ್ಮಿ -> ಆಮ್ಆದ್ಮಿ), 2026-08-14
#   gen5: abbreviation points dropped (एच. एफ. सी. एल -> एच एफ सी एल), which
#         is the form transcripts actually contain, 2026-08-14
#   gen6: keys lowercased — ALL-CAPS terms were being mistranslated (FLOOD ->
#         पानी) and poisoning search with common words, 2026-08-14
#   gen7: head noun added when a ONE-word query returns a clause (rain ->
#         बारिश हो रही है + बारिश), 2026-08-14
GEN = 7
CACHE_PARAMS = f"v{translit_cache.SCHEMA_VERSION}:gen{GEN}:model={MODEL}"

_cache = {}
_cache_lock = threading.Lock()

# Only the languages the archive transcribes (user, 2026-10-09: "also trimmed to
# 11 in alerts and keywords", as the Search page's engine asks since 17:57). The
# other 11 of the model's 22 were translated, cached and used only as sibling-
# script forms (memory: renewable came back नवीकरणीय under Nepali). Cached
# answers keep all 22 and are filtered when read; a new term is translated into
# these only, half the model's time. TRANSLATE_ARCHIVE_ONLY=0 = all 22.
ARCHIVE_ONLY = os.environ.get("TRANSLATE_ARCHIVE_ONLY", "1") == "1"


# the Search page's engine's own list (hsearch /api/health), re-read every 10 min
SEARCH_HEALTH_URL = os.environ.get("HSEARCH_URL", "http://127.0.0.1:5010").rstrip("/") + "/api/health"
_langs, _langs_at = None, 0.0


def _archive_languages():
    """The languages search uses, English aside (11 today: Urdu has a channel,
    no searched script), or None -- every language -- when switched off. From
    the search engine itself; while it is down, the enabled channels' languages."""
    global _langs, _langs_at
    if not ARCHIVE_ONLY:
        return None
    if _langs is not None and time.monotonic() - _langs_at < 600:
        return _langs
    got = None
    try:
        got = requests.get(SEARCH_HEALTH_URL, timeout=3).json().get("archive_languages")
    except Exception:
        pass
    if not got:
        try:
            import db
            got = [r["language"] for r in db.query("SELECT DISTINCT language FROM channel_config WHERE enabled = 1")]
            got = [l for l in got if l != "urdu"]
        except Exception:
            got = None
    got = sorted(l for l in (got or []) if l != "english") or None
    if got:
        _langs, _langs_at = got, time.monotonic()
    return got


def _only_archive(raw):
    keep = _archive_languages()
    if not keep or not isinstance(raw, dict):
        return raw
    keep = set(keep)
    return {l: f for l, f in raw.items() if l in keep}

# ONLY ORDINARY ENGLISH WORDS ARE TRANSLATED. A name or an acronym has no
# meaning to carry across, so the model invents one, and what it invents is a
# common word that matches everywhere (measured 2026-09-17):
#
#   SWFI    -> डब्ल्यू (the letter W)   1,554 chunks in the EXACT tab
#   i brics -> मैं ब्रिक्स / میں برکس ("i" as the pronoun I)
#   gemini  -> मिथुन (the zodiac sign), ola -> ओला (wet, in Marathi)
#
# The test is the system word list, lowercase entries only: it spells names
# with a capital (Cochin, Gemini, Lakshmi, Modi) and has no entry at all for
# SWFI, BRICS or Tata, while flood, renewable, police and prime minister are
# there. Every word of the term must pass, and be at least 3 letters — the
# translation cache held 1,295 terms, most of them half-typed search fragments
# ("chat g", "b r e") and names; this keeps 243. A name that is also an English
# word (trump, nifty) still passes, which is what removing a spelling is for.
# No word list on the box means no gate — the old behaviour, not a silent loss.
WORDLISTS = ("/usr/share/dict/american-english", "/usr/share/dict/british-english")
MIN_WORD = 3
_words = None


def translatable(keyword: str) -> bool:
    """Is `keyword` made only of ordinary English words? See WORDLISTS."""
    global _words
    if _words is None:
        found = set()
        for path in WORDLISTS:
            try:
                with open(path, encoding="utf-8", errors="ignore") as fh:
                    found.update(w.strip() for w in fh if w.strip().islower())
            except OSError:
                pass
        _words = found
    if not _words:
        return True
    tokens = keyword.split()
    return bool(tokens) and all(
        len(t) >= MIN_WORD and re.fullmatch(r"[a-z]+", t) and t in _words
        for t in (tok.lower() for tok in tokens))

# Terms whose background translation is already running — see variants_for.
_inflight = set()
_inflight_lock = threading.Lock()


def _fetch(key):
    """Translate one term and cache it. Runs on a worker thread."""
    global _down_until
    langs = _archive_languages()
    try:
        r = requests.get(f"{SERVICE_URL}/translate", timeout=TIMEOUT,
                         params={"word": key, **({"langs": ",".join(langs)} if langs else {})})
        r.raise_for_status()
        raw = r.json()
    except Exception:
        _down_until = time.monotonic() + DOWN_FOR_SEC
        return
    if not isinstance(raw, dict) or "error" in raw:
        return
    with _cache_lock:
        _cache[key] = raw
    translit_cache.put("xlate", key, "", CACHE_PARAMS, raw)


def variants_for(keyword: str) -> dict:
    """{language: [translated form, ...]} — {} when disabled or not yet known.

    NEVER BLOCKS ON THE MODEL. A cache hit answers; a miss returns {} and
    schedules the translation in the background, so the term has it from the
    next search onwards.

    This is deliberate, and it is what makes the feature safe to leave on. The
    model is ~5 s for 22 languages on an idle GPU and was measured at over
    SIX MINUTES with the ASR pool saturating the card — and search shares that
    card. Translating inline made a first search hostage to whatever ASR
    happened to be doing; the caller now degrades to transliteration for one
    search instead of hanging for all of them.

    Only ONE fetch per term is ever in flight: search and suggest ask for the
    same terms repeatedly, and without this a slow model turns each retry into
    another queued job on an already-contended device.

    Raw service output: script filtering, stemming and the conjunct-drop rules
    are the caller's job, so an edit to those rules takes effect on the next
    search instead of waiting for a cache refill.
    """
    if not ENABLED:
        return {}
    # LOWERCASED, always. Case carries real meaning for the transliterator —
    # an ALL-CAPS token is an initialism and gets letter names (NDF -> एनडीएफ)
    # — so callers resolve a term in both cases and OR the results. Handing
    # that uppercase form to a TRANSLATION model is nonsense: meaning has no
    # case, and all-caps is out of distribution for IndicTrans2, which
    # silently returns a different word rather than failing.
    #
    #   flood -> बाढ़ / पूर / வெள்ளம் / ಪ್ರವಾಹ      (correct)
    #   FLOOD -> पानी / पाणी / இரத்தம் / ನೀರು      (water — and blood in Tamil)
    #
    # Those wrong words are common ones, so they matched everywhere: a search
    # for "flood" returned 12,299 results dominated by पानी. Folding the case
    # here fixes every caller at once and halves the cache besides.
    key = keyword.strip().lower()
    if not key or not translatable(key):
        return {}

    with _cache_lock:
        if key in _cache:
            return _only_archive(_cache[key])

    stored = translit_cache.get("xlate", key, "", CACHE_PARAMS)
    if stored is not None:
        with _cache_lock:
            _cache[key] = stored
        return _only_archive(stored)

    if time.monotonic() >= _down_until:
        with _inflight_lock:
            if key not in _inflight:
                _inflight.add(key)
                threading.Thread(target=_fetch_once, args=(key,),
                                 daemon=True).start()
    return {}


def _fetch_once(key):
    try:
        _fetch(key)
    finally:
        with _inflight_lock:
            _inflight.discard(key)


def pending(keyword: str) -> bool:
    """Is a translation for this term enabled but not yet available?

    Callers that CACHE a resolved term need this. Because variants_for answers
    a cold term with {} and fills in the background, anything memoising that
    first answer would serve a knowingly-incomplete variant list for the whole
    life of its entry — and the operator, seeing too few results, searches the
    same word again and gets the identical wrong answer from the cache.
    """
    if not ENABLED:
        return False
    key = keyword.strip().lower()
    if not key:
        return False
    # A term `variants_for` will never translate is not "not yet" available,
    # it is never available — and saying otherwise told every caller that
    # caches to wait for something that was never coming.
    #
    # This gate is the same one variants_for applies, and leaving it out here
    # was the whole of why the dashboard never felt warm. `translatable()`
    # admits only real English dictionary words, so every PROPER NOUN answered
    # False there (no fetch is scheduled, correctly — IndicTrans2 has nothing
    # to say about "mahaveer jain") and True here, permanently. No xlate row
    # can ever appear for it, so `pending` stayed true for the life of the
    # process, `_resolve_term_uncached` scored the resolution `incomplete`,
    # and it was never stored. Measured 2026-09-19: the same search re-ran its
    # full resolution every time — 5-9 s per repeat and per band-tab click,
    # with the match set already built and costing 0.03 s. Proper nouns are
    # what this archive is searched for, so the terms that needed the cache
    # most were exactly the ones excluded from it.
    if not translatable(key):
        return False
    with _cache_lock:
        if key in _cache:
            return False
    return translit_cache.get("xlate", key, "", CACHE_PARAMS) is None
