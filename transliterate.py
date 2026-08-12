"""English -> Indic transliteration variants.

Primary: the IndicXlit microservice (translit_service/, its own venv on
:5004) which returns top-k candidate spellings per language. Fallback when
the service is down: rule-based indic_transliteration (one canonical form
per script — degraded but functional).
"""
import itertools
import os
import threading
import time
import unicodedata

import requests
from indic_transliteration import sanscript

import languages
import translit_cache

from translit_letters import (WORD_FORMS, acronym_forms, initialisms,
                              is_acronym, number_words)

SERVICE_URL = os.environ.get("TRANSLIT_SERVICE_URL", "http://127.0.0.1:5004").rstrip("/")

# How many spellings to ask the service for. Unset now means "the whole beam"
# rather than 8 — the service bounds this by its own TRANSLIT_BEAM, so the two
# numbers can no longer disagree in the direction that silently loses
# candidates. A term is one beam search ever (translit_cache), so depth is
# paid once and read back forever; what it costs per SEARCH is one corpus
# probe per extra spelling, and those are answered in a single indexed query
# against segments_vocab.
TOPK = int(os.environ.get("TRANSLIT_TOPK", "0")) or None

# How long to stop calling the service after it fails to answer. Without this a
# dead :5004 costs a full `requests` timeout PER UNCACHED TERM PER REQUEST, so
# a search page that should degrade to rule-based spellings in milliseconds
# instead hangs for a minute. One failure buys quiet for this long; the next
# request after it tries again.
DOWN_FOR_SEC = float(os.environ.get("TRANSLIT_DOWN_FOR_SEC", "30"))
_down_until = 0.0

# Everything outside the cache key that changes the answer. TOPK is read from
# the environment at import, so raising it makes every lookup miss and refill
# under a new params string rather than serving a silently narrower list.
# "beam" is the unset case, whose answer depends on the service's own width —
# entries stored under an explicit topk stay valid and simply go unread.
CACHE_PARAMS = f"v{translit_cache.SCHEMA_VERSION}:topk={TOPK or 'beam'}"

# Scripts indic_transliteration can actually render for the RULE-BASED
# fallback. Deliberately a subset of languages.LANGUAGES: sanscript has no
# Perso-Arabic, Meetei Mayek or Ol Chiki target, so Kashmiri/Urdu, Manipuri
# and Santali have no fallback and depend on the IndicXlit service being up.
# The nine Devanagari languages all share one sanscript target, which is
# correct — the script is the same, only the vocabulary differs.
_SANSCRIPT = {
    "Devanagari": sanscript.DEVANAGARI, "Kannada": sanscript.KANNADA,
    "Tamil": sanscript.TAMIL,           "Telugu": sanscript.TELUGU,
    "Bengali": sanscript.BENGALI,       "Gujarati": sanscript.GUJARATI,
    "Gurmukhi": sanscript.GURMUKHI,     "Malayalam": sanscript.MALAYALAM,
    "Odia": sanscript.ORIYA,
}
LANG_SCRIPTS = {name: _SANSCRIPT[script]
                for name, script in languages.LANGUAGE_SCRIPTS.items()
                if script in _SANSCRIPT}

# Every transcribable language, including the ones with no rule-based
# fallback — this drives script DETECTION and the junk filter, which must
# cover anything the ASR can emit.
SCRIPT_RANGES = languages.SCRIPT_RANGES

_cache = {}
_cache_lock = threading.Lock()


def _strip_joiners(s: str) -> str:
    """Remove zero-width (non-)joiners — invisible, and absent in ASR text."""
    return s.replace("‌", "").replace("‍", "").strip()


def is_clean_script(s: str, language: str) -> bool:
    """Is this a spellable word in the language's own script?

    The IndicXlit beam has a joint output vocabulary and no notion of a valid
    syllable, so on short or out-of-vocabulary input (a half-typed "pol",
    "nga") it emits two kinds of unspellable junk:

      - strings starting with a combining mark — ोल, ंगा — which render as a
        dotted circle because there is no base consonant to attach to;
      - other scripts leaking in — ಪಿಎಫ್এನ್ (Bengali এ inside Kannada),
        عాజ్ (Arabic ع inside Telugu).

    Both reach the user as garbage search variants, so every candidate must
    start with a letter and stay inside its own Unicode block. Space is
    allowed: multi-token variants ("पी एम मोदी") are joined with it.
    """
    lo, hi = SCRIPT_RANGES.get(language, (0, 0))
    if not s or unicodedata.category(s[0])[0] != "L":
        return False
    return all(ch == " " or lo <= ord(ch) <= hi for ch in s)


# The virama (conjunct-former) of every script the ASR can emit. One entry per
# SCRIPT, not per language — Devanagari's U+094D serves all nine Devanagari
# languages. Ol Chiki and Perso-Arabic have no virama and so contribute
# nothing; Meetei Mayek's apun iyek U+ABED plays the same role.
VIRAMAS = (
    "्"  # Devanagari  hi mr ne sa mai doi brx kok sd
    "্"  # Bengali     as bn
    "੍"  # Gurmukhi    pa
    "્"  # Gujarati    gu
    "୍"  # Odia        or
    "்"  # Tamil       ta
    "్"  # Telugu      te
    "್"  # Kannada     kn
    "്"  # Malayalam   ml
    "꯭"  # Meetei Mayek apun iyek  mni
)
# Anusvara-final stems are TELUGU-ONLY: Telugu plurals replace the final
# anusvara (వర్షం -> వర్షాలు), so the bare stem is needed for recall.
# Extending the rule to Kannada was measured to produce only homograph junk
# ("varsham" stem ವರ್ಷ matches ವರ್ಷಗಳಲ್ಲಿ "in years" — 15 segments).
# Hindi anusvara is lexical — never stripped. The matcher's right-boundary
# rule still covers both anusvaras (ANUSVARAS_BOUND).
ANUSVARAS = "ం"
ANUSVARAS_BOUND = "ంಂ"


def _prune_prefixes(variants):
    """Drop a DEEP-ranked, SHORT variant that is a proper prefix of a
    higher-ranked one (पार्ट at rank 10 ⊂ पार्टी at rank 1): such tail
    candidates are truncation fuzz, and as prefixes they match strictly more
    text than the longer form — all of it junk (पार्टनरशिप, डिपार्टमेंट).

    Both conditions matter: an EARLY-ranked prefix is usually the real
    unsuffixed word with the fuzz ranked above it (सरकार rank 4 ⊂ सरकारा
    rank 1 — pruning it would lose all 79 real सरकार segments), so rank
    must be deep (>=7) and the variant short (<=5 codepoints) before it is
    dropped. Runs on raw beam output only — deliberately generated stems
    are prefixes of their parent by design."""
    out = []
    for rank0, v in enumerate(variants):
        if (rank0 >= 6 and len(v) <= 5
                and any(o != v and o.startswith(v) for o in out)):
            continue
        out.append(v)
    return out


def _expand_stems(variants):
    """Dravidian case suffixes replace a word-final virama (பாகிஸ்தான் ->
    பாகிஸ்தானின்) or anusvara (వర్షం -> వర్షాలు), so such variants also get
    their bare stem, which substring-matches every inflected form. Stems
    under 4 codepoints are too collision-prone to store (இரண் -> இரణ would
    match இரண்டு, Tamil for "two" — 96 junk segments in the recall audit)."""
    out = []
    for v in variants:
        out.append(v)
        # Spaced forms (acronyms: "సి ఎం") must not be stemmed — stripping
        # the anusvara off the last letter-name just makes noise ("సి ఎ").
        if v and v[-1] in VIRAMAS + ANUSVARAS and " " not in v:
            stem = v[:-1]
            if len(stem) >= 4:
                out.append(stem)
    return list(dict.fromkeys(out))


def _conjunct_drops(variants):
    """ASR frequently simplifies a conjunct by dropping its virama — Hindi
    ASR wrote Trump as ट्रमप (not ट्रम्प) in 36 real segments — so every
    space-free variant also gets forms with one internal virama removed.
    Word-final viramas are the stem rule's job; short variants are skipped
    for the usual collision reasons."""
    out = list(variants)
    for v in variants:
        if " " in v or len(v) < 5:
            continue
        for i, ch in enumerate(v):
            if ch in VIRAMAS and 0 < i < len(v) - 1:
                out.append(v[:i] + v[i + 1:])
    return list(dict.fromkeys(out))


def _postprocess(raw):
    """The service's raw answer -> {lang: [variant, ...]}.

    IndicXlit appends invisible ZWNJ/ZWJ after final consonants in Dravidian
    scripts; ASR text never contains them, so they'd break exact substring
    matching. Strip before storing. is_clean_script runs first so the
    prune/stem/conjunct rules operate on spellable input only.

    Iterate every transcribable language, NOT LANG_SCRIPTS: that map is only
    the subset indic_transliteration can render for the offline fallback, and
    using it here silently dropped Kashmiri, Urdu and Manipuri from the
    service's answer — the keyword page showed 16 languages while IndicXlit
    had returned 19.

    Kept separate from the fetch because it runs on every CACHE READ too: what
    is stored is the raw beam output, so an edit to these rules takes effect
    immediately instead of waiting for a cache that no longer matches the code.
    """
    return {lang: _conjunct_drops(_expand_stems(_prune_prefixes(list(dict.fromkeys(
                s for s in (_strip_joiners(v) for v in raw.get(lang, []))
                if s and is_clean_script(s, lang))))))
            for lang in SCRIPT_RANGES}


def variants_for(keyword: str):
    """Returns ({lang: [variant, ...]}, source) where source is
    'indicxlit' or 'rule-based'."""
    # Case matters: ALL-CAPS tokens are initialisms (PM Modi -> पीएम मोदी),
    # so the raw keyword is sent and cached as typed.
    global _down_until
    raw_kw = keyword.strip()
    key = raw_kw
    with _cache_lock:
        if key in _cache:
            return _cache[key]

    # Second layer, and the one that survives a restart.
    stored = translit_cache.get("xlit", raw_kw, "", CACHE_PARAMS)
    if stored is not None:
        result = _postprocess(stored)
        with _cache_lock:
            _cache[key] = (result, "indicxlit")
        return result, "indicxlit"

    raw = None
    if time.monotonic() >= _down_until:
        try:
            params = {"word": raw_kw}
            if TOPK:
                params["topk"] = TOPK
            r = requests.get(f"{SERVICE_URL}/transliterate",
                             params=params, timeout=60)
            r.raise_for_status()
            raw = r.json()
        except Exception:
            _down_until = time.monotonic() + DOWN_FOR_SEC

    if raw is not None:
        result, source = _postprocess(raw), "indicxlit"
    else:
        # ITRANS is case-sensitive (T=retroflex ट, t=dental त), so the
        # fallback gets the keyword as typed, not lowercased.
        result = {lang: [v for v in vs if is_clean_script(v, lang)]
                  for lang, vs in _rule_based(raw_kw).items()}
        source = "rule-based"

    # Only cache real IndicXlit results — a cached fallback would keep
    # serving degraded variants after the service comes back up.
    if source == "indicxlit":
        with _cache_lock:
            _cache[key] = (result, source)
        translit_cache.put("xlit", raw_kw, "", CACHE_PARAMS, raw)
    return result, source


def _rule_based(key: str) -> dict:
    tokens = key.split()
    out = {}
    for lang, script in LANG_SCRIPTS.items():
        try:
            per_tok = []
            for tok in tokens:
                if is_acronym(tok):
                    per_tok.append(acronym_forms(tok, lang))
                else:
                    v = sanscript.transliterate(tok, sanscript.ITRANS, script).strip()
                    cands = [v] if v and v != tok else []
                    if not cands and number_words(tok):
                        cands = [tok]
                    per_tok.append(cands)
            if not per_tok or any(not p for p in per_tok):
                base = []
            else:
                combos = itertools.product(*per_tok)
                base = list(dict.fromkeys(" ".join(c) for c in combos))[:4]
            # Additive spoken-form extras, mirroring the service (appended
            # after the base so nothing existing changes): WORD_FORMS
            # lexicon + Hindi number words + auto-initialisms.
            extras = []
            tops = [p[0] if p else None for p in per_tok]
            if all(t is not None for t in tops):
                for ti, tok in enumerate(tokens):
                    forms = list(WORD_FORMS.get(tok.lower(), {}).get(lang, []))
                    nw = number_words(tok)
                    if nw and lang == "hindi":
                        forms.append(nw["hindi"])
                    for f in forms:
                        extras.append(" ".join(f if tj == ti else tops[tj]
                                               for tj in range(len(tokens))))
            for ini in initialisms(tokens):
                extras.extend(acronym_forms(ini, lang))
            out[lang] = list(dict.fromkeys(base + extras))
        except Exception:
            out[lang] = []
    return out
