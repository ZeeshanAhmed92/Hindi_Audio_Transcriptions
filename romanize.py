"""Indic -> roman ("English") readings of a native-script word.

The mirror image of transliterate.py. That module answers "an operator typed
Modi, what might the ASR have written?"; this one answers the question the
Search and Reports pages ask — "the transcript says मोदी, what does that say
in English letters?" — for an operator who cannot read the script.

Primary: the IndicXlit microservice's /romanize (translit_service/, its own
venv on :5004), which runs the indic->en checkpoint and returns real English
spellings for names it knows: कांग्रेस -> congress, अमेरिका -> america,
ट्रम्प -> trump. Words go over in one batched request per page of results,
because the model costs ~80 ms each.

Fallback when the service is down: a rule-based pass through
indic_transliteration, which is a MECHANICAL letter-for-letter reading, not a
spelling — कांग्रेस comes back "kangres". It keeps the page useful, and
callers can tell the two apart by the returned source.
"""
import concurrent.futures as cf
import os
import re
import threading
import unicodedata

import requests
from indic_transliteration import sanscript

import languages
import translit_cache
import transliterate

SERVICE_URL = os.environ.get("TRANSLIT_SERVICE_URL", "http://127.0.0.1:5004").rstrip("/")
TOPK = int(os.environ.get("ROMANIZE_TOPK", "4"))

# How close a reading must be to the word it claims to read, as a percentage,
# before it is shown. The service measures it by transliterating the reading
# BACK and comparing in the source script (translit_service._verify_score) —
# the only place the two are comparable at all.
#
# 90 is the operator's number and the corpus agrees with it: measured over the
# names this archive actually contains, every best reading scored 94.7-100
# (congress, share, underline, america all 100) while the beam's junk
# alternates fell below — मोदी/"modhi" 75, ट्रम्प/"trumph" 83, and, most to the
# point, अंडरलाइंग/"underline" 88.9, which is a real English word and the wrong
# one. Lowering this admits confident misreadings; raising it starts cutting
# correct spellings of longer words.
MIN_SCORE = float(os.environ.get("ROMANIZE_MIN_SCORE", "90"))

# One HTTP call carries a whole page of words; the timeout has to cover the
# model's ~80 ms each, the ~4x that verification adds, and a possible
# first-call model load (~20 s).
TIMEOUT = float(os.environ.get("ROMANIZE_TIMEOUT", "120"))

# Language groups read at once. The service is one process holding one model,
# so this overlaps the request latency rather than the model's own work — which
# is still most of the win, and going wider only queues inside fairseq.
MAX_PARALLEL = int(os.environ.get("ROMANIZE_PARALLEL", "4"))

_cache = {}          # (word, code, topk, min_score) -> [roman, ...]
_cache_lock = threading.Lock()


def _params(topk):
    """Everything besides the word that changes its reading.

    Both halves matter and both must be in the key: the service's own cache is
    keyed (tok, code, topk, min_score), so a cache of ours that ignored either
    would answer a different question than the one asked. `:g` normalises 90
    and 90.0 to one string so a float default cannot split the cache in two.
    """
    return (f"v{translit_cache.SCHEMA_VERSION}:topk={int(topk)}"
            f":min={float(MIN_SCORE):g}")

# Scripts whose written form carries an inherent 'a' that the modern language
# does NOT pronounce at the end of a word: सरकार is sarkar, never "sarkara".
# The rule is Indo-Aryan; Dravidian scripts write the final vowel they mean,
# and Sanskrit pronounces it, so neither is stripped.
_SCHWA_SCRIPTS = {"Devanagari", "Bengali", "Gujarati", "Gurmukhi", "Odia"}
_NO_SCHWA_DROP = {"sanskrit"}

# IAST is the least lossy scheme sanscript can emit, but it spells with
# diacritics no operator wants to read. Folded to plain ASCII the way Indian
# English writes these sounds (श -> sh, ण -> n).
_IAST_FOLD = {
    "ā": "a", "ī": "i", "ū": "u", "ē": "e", "ō": "o",
    "ṛ": "ri", "ṝ": "ri", "ḷ": "li", "ḹ": "li",
    "ṃ": "n", "ṁ": "n", "ṅ": "n", "ñ": "n", "ṇ": "n", "ṉ": "n",
    "ṭ": "t", "ḍ": "d", "ś": "sh", "ṣ": "sh", "ḥ": "h", "ẖ": "h",
    "ḫ": "h", "ṟ": "r", "ḻ": "l", "ĕ": "e", "ŏ": "o", "̃": "n",
    # sanscript writes the Dravidian short e/o with a grave accent; unfolded
    # they are not ASCII and _fold would drop the vowel entirely.
    "è": "e", "ò": "o", "à": "a", "ê": "e", "ô": "o",
}

# Candra vowels write the English sounds Indic scripts have no letter for
# (पॉलिसी, बैंक). No ITRANS or IAST equivalent exists, so sanscript passes
# them through untouched and the reading comes back with a Devanagari
# character still embedded in it — so they are folded to the nearest plain
# vowel BEFORE transliterating.
_CANDRA = {"ॉ": "ो", "ॅ": "े", "ऑ": "ओ", "ऍ": "ए"}


def _code_for(word, language):
    """IndicXlit source code for a word, or None if nothing can read it.

    A language IndicXlit has no model for borrows its same-script sibling
    (Dogri and Sindhi are Devanagari, so Hindi reads them correctly) — the
    same proxy rule roman search uses. With no language at all, the word's
    own script picks one.
    """
    if not language:
        language = _script_language(word)
    if not language:
        return None
    code = languages.XLIT_CODES.get(language)
    if code:
        return code
    proxy = languages.XLIT_PROXY.get(language)
    return languages.XLIT_CODES.get(proxy) if proxy else None


def _script_language(word):
    """The language to read an unlabelled word as, from its first letter.

    Nine languages share Devanagari and two share Bengali, so this can only
    ever be a guess; it prefers the largest, which is what an unlabelled word
    in this archive almost always is. Callers that know the language pass it.
    """
    for ch in word or "":
        cp = ord(ch)
        cands = [l for l, (lo, hi) in languages.SCRIPT_RANGES.items()
                 if lo <= cp <= hi]
        if not cands:
            continue
        for preferred in ("hindi", "bengali", "urdu"):
            if preferred in cands:
                return preferred
        return sorted(cands)[0]
    return None


def is_native(word):
    """True when the word is written in a transcribable Indic script.

    Roman words need no reading, and asking for one gets the beam's respelling
    of an English word back ("share" -> "sheyar"), which is worse than nothing.
    """
    return any(_script_language(ch) for ch in (word or "") if ch.strip())


def roman_map(words, language=None, topk=None):
    """({word: [roman, ...]}, source) for a batch of native-script words.

    Everything not already cached goes over in ONE request. Roman words are
    passed through as themselves, so callers can hand over a mixed list.

    `source` is 'indicxlit' when the service answered, 'rule-based' when it
    was unreachable, and 'local' when no call was needed at all — every word
    already cached, already roman, or in a script nothing can read.
    """
    topk = topk or TOPK
    params = _params(topk)
    out, pending, codes = {}, [], {}
    for w in dict.fromkeys(words or []):
        w = (w or "").strip()
        if not w:
            continue
        if not is_native(w):
            out[w] = [w]
            continue
        code = _code_for(w, language)
        if not code:
            out[w] = []
            continue
        codes[w] = code
        with _cache_lock:
            hit = _cache.get((w, code, topk, MIN_SCORE))
        if hit is None:
            pending.append(w)
        else:
            out[w] = hit
    if not pending:
        return out, "local"

    source = "indicxlit"
    # One request per source code. In practice a page is one language, so this
    # is one call; a mixed page pays a call per script rather than per word.
    by_code = {}
    for w in pending:
        by_code.setdefault(codes[w], []).append(w)

    # The durable layer first, one statement per group. Keyed on corpus words
    # rather than on queries, so a reading fetched for "sarkar" is already
    # there for "sarkaar", "sarkari", and every later search reaching the same
    # spelling.
    todo = {}
    for code, group in by_code.items():
        stored = translit_cache.get_many("roman", group, code, params)
        if stored:
            with _cache_lock:
                for w, forms in stored.items():
                    _cache[(w, code, topk, MIN_SCORE)] = forms
            out.update(stored)
        rest = [w for w in group if w not in stored]
        if rest:
            todo[code] = rest
    if not todo:
        return out, source

    def _fetch(item):
        code, group = item
        return code, group, _service_romanize(group, code, topk)

    # Concurrently, because these are independent HTTP calls to one service and
    # the caller is a person watching a table. A term whose spellings span five
    # scripts used to pay five round trips end to end; now it pays the slowest
    # one. Bounded so a mixed page cannot open nineteen sockets at once.
    if len(todo) > 1:
        with cf.ThreadPoolExecutor(max_workers=min(len(todo), MAX_PARALLEL)) as ex:
            results = list(ex.map(_fetch, todo.items()))
    else:
        results = [_fetch(next(iter(todo.items())))]

    for code, group, got in results:
        if got is None:
            source = "rule-based"
            got = {w: _rule_based(w, language) for w in group}
        else:
            with _cache_lock:
                for w, forms in got.items():
                    _cache[(w, code, topk, MIN_SCORE)] = forms
            # An empty list IS an answer: the service replied and no reading
            # cleared MIN_SCORE. Storing it is the whole point — otherwise
            # every word the model cannot read is re-queried forever.
            translit_cache.put_many("roman", got, code, params)
        out.update(got)
    return out, source


def roman_for(word, language=None):
    """The single best roman reading of one word, or "" if there is none."""
    forms = roman_map([word], language)[0].get((word or "").strip(), [])
    return forms[0] if forms else ""


def _service_romanize(words, code, topk):
    """{word: [roman, ...]} from the microservice, or None if it is down."""
    try:
        r = requests.get(f"{SERVICE_URL}/romanize",
                         params=[("word", w) for w in words]
                                + [("lang", code), ("topk", topk),
                                   ("min_score", MIN_SCORE)],
                         timeout=TIMEOUT)
        r.raise_for_status()
        got = r.json().get("roman") or {}
    except Exception:
        return None
    # A word the service answered for but could not read still counts as an
    # answer — falling back per-word would mix two spelling conventions in one
    # row. Only a dead service switches the whole batch over.
    return {w: [str(v) for v in (got.get(w) or [])] for w in words}


def _pre_normalize(word):
    """Fold the marks sanscript cannot read: nuktas and candra vowels.

    NFD splits क़ into क + U+093C, and the base letter is what the scheme
    knows; the nukta's own sound distinction (ज़ za vs ज ja) is lost, which is
    the accepted cost of a fallback that renders at all.
    """
    out = "".join(_CANDRA.get(ch, ch) for ch in word)
    out = unicodedata.normalize("NFD", out)
    return "".join(ch for ch in out if ch != "़")


def _fold(iast):
    out = unicodedata.normalize("NFC", iast).lower()
    for src, dst in _IAST_FOLD.items():
        out = out.replace(src, dst)
    # ASCII only, deliberately: anything the scheme could not read is still in
    # its own script here, and a stray Devanagari letter inside a roman word
    # is exactly what this function exists to prevent. \w would keep it.
    return re.sub(r"[^a-z0-9 '-]", "", out)


def _drop_final_schwa(iast):
    """sarakāra -> sarakār. Word-final only, and BEFORE the fold to ASCII.

    Order matters: in IAST the inherent schwa is a bare `a` and a written
    ा is `ā`, so the two are still distinguishable here. Folding first
    collapses them and the rule then eats real vowels — अमेरिका would come
    back "amerik".

    Hindi also drops schwas mid-word (सरकार is sarkar, not sarakar), but the
    rule that decides which ones needs the syllable structure of the whole
    word and gets it wrong on names, which is the entire vocabulary this
    fallback is asked about. Final schwa is the unambiguous, always-safe part
    of it — and the one whose absence reads as broken.
    """
    def strip(tok):
        if len(tok) > 3 and tok.endswith("a") and tok[-2] not in "aāiīuūeēoō":
            return tok[:-1]
        return tok
    return " ".join(strip(t) for t in iast.split())


def _rule_based(word, language=None):
    """Mechanical reading, used only while the service is unreachable.

    MIN_SCORE does not apply and nothing is filtered: this is a letter-for-
    letter reading of the word itself, not a guess at a spelling, so it is
    exactly as close to the word as a reading can be. What it is not is
    English — कांग्रेस comes back "kangres", never "congress".
    """
    lang = language or _script_language(word)
    scheme = transliterate.LANG_SCRIPTS.get(lang)
    if not scheme:
        return []
    try:
        iast = sanscript.transliterate(_pre_normalize(word), scheme,
                                       sanscript.IAST)
    except Exception:
        return []
    if (languages.LANGUAGE_SCRIPTS.get(lang) in _SCHWA_SCRIPTS
            and lang not in _NO_SCHWA_DROP):
        iast = _drop_final_schwa(iast)
    roman = _fold(iast).strip()
    return [roman] if roman else []
