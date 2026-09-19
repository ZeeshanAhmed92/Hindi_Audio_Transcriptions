"""English -> Indic keyword variants.

Two independent sources, merged here into one {language: [variant, ...]}:

  1. TRANSLITERATION — how the word SOUNDS in each script. The IndicXlit
     microservice (translit_service/, its own venv on :5004), top-k candidate
     spellings per language. Falls back to rule-based indic_transliteration
     when the service is down (one canonical form per script — degraded but
     functional).
  2. TRANSLATION — what the word MEANS. The IndicTrans2 microservice
     (translate.py, :5008), at most one form per language, off unless
     TRANSLATE_VARIANTS=1. No fallback: a rule can spell a sound, but nothing
     can translate without a model.

The two are merged, never chained — feeding a translated (already-native)
word back into transliteration returns it unchanged for its own script and
nothing for the other 21, with no error to notice. Transliterated forms keep
their beam order and come FIRST; translations are appended, so enabling the
second source cannot reorder or displace anything the first produced.
"""
import itertools
import os
import threading
import time
import unicodedata

import requests
from indic_transliteration import sanscript

import languages
import synonyms
import translate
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
#
# GEN is that same idea for changes on the SERVICE side, which the params
# string cannot otherwise see. Bump it whenever the service starts generating
# a different SET of variants for an unchanged request, or every already-cached
# term keeps serving the old answer forever while new terms get the new one —
# a split that silently depends on when a keyword was first searched.
#   gen2: one-token word splits (penthouse -> पेंट हाउस), 2026-08-14
GEN = 2
CACHE_PARAMS = f"v{translit_cache.SCHEMA_VERSION}:gen{GEN}:topk={TOPK or 'beam'}"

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


def _merge_translations(result, keyword):
    """Append this keyword's translated forms after its transliterated ones.

    The translations go through the SAME _postprocess as beam output, so a
    translated word gets the stem and conjunct-drop variants the ASR's own
    spelling habits need — those rules are about how the script is written,
    not about where the word came from.

    Appended, never interleaved: transliterated spellings keep their beam
    order at the front, so turning TRANSLATE_VARIANTS on can only lengthen the
    list. The union of keys is taken rather than result's own, because the
    rule-based fallback covers nine scripts while translation covers all 22 —
    iterating `result` would silently drop translations for the rest.
    """
    raw = translate.variants_for(keyword)
    if not raw:
        return result
    extra = _postprocess(raw)
    # Synonyms of the TRANSLATION, not of the keyword: IndoWordNet is an Indic
    # dictionary, so it is the native word that has synonyms to look up. They
    # go last, after both beam and translation, and so can only lengthen the
    # list — see synonyms.py for how the sense is chosen.
    syn = _postprocess(synonyms.expand(raw))
    return {lang: list(dict.fromkeys(result.get(lang, [])
                                     + extra.get(lang, [])
                                     + syn.get(lang, [])))
            for lang in set(result) | set(extra) | set(syn)}


def semantic_forms(keyword: str) -> set:
    """Every form that came from MEANING rather than from the beam.

    The variant map merges three sources into one list per language, and by
    the time a caller reads it a translation is indistinguishable from the
    beam's fortieth guess. Ranking needs them apart: a transliteration can be
    checked by reading it back, and a translation cannot — बाढ़ is the right
    answer for "flood" and reads "baadh", which scores like an unrelated word.
    Scoring them together is how a search either trusts the beam's tail or
    throws its translations away.

    Returns TWO maps, ({form: langs} translated, {form: langs} synonym-only).

    Kept apart because they are not equally trustworthy. A translation is one
    hop — IndicTrans2 saying "this word means what you typed". A synonym is
    two: IndoWordNet saying "this word means something like a word that means
    what you typed", and the second hop is where the sense drifts. "ola"
    translates to Marathi ओला, which means WET, whose synset yields आर्द्र
    (moist); "modi" reaches ગાંધી the same way. Both are correct synonyms of
    the wrong sense.

    Each map says WHICH languages produced the form, not just that some
    language did. The caller needs that to tell a translation
    into a language the archive holds from one into a language it does not:
    "ola" translates to अला in BODO, the archive has no Bodo at all, and that
    spelling then matched 260 Hindi segments and led the exact tab. Same shape
    as the Maithili एल leak in _beam_ranks, arriving by the other road.

    Same two calls _merge_translations makes, so the answer is exactly the set
    of forms it contributed, and both are memoised.
    """
    raw = translate.variants_for(keyword)
    if not raw:
        return {}, {}
    direct, syn = {}, {}
    for m, out in ((_postprocess(raw), direct),
                   (_postprocess(synonyms.expand(raw)), syn)):
        for lang, forms in m.items():
            for f in forms or []:
                out.setdefault(f, set()).add(lang)
    return direct, {f: ls for f, ls in syn.items() if f not in direct}


def variants_for(keyword: str, translate_ok: bool = True, split: bool = True,
                 langs=None, initialisms: bool = True):
    """Returns ({lang: [variant, ...]}, source) where source is
    'indicxlit' or 'rule-based'.

    `translate_ok=False` suppresses the translation source entirely, for
    callers that fire on input the user has not finished typing. Search-as-
    you-type reached this function on every keystroke, so the translation
    cache filled with `f`, `fl`, `floo`, `FLOO`, `prime m` — each one a real
    22-language model run, on the same GPU the ASR pool is saturating, for a
    term nobody searched for.

    `langs` (an iterable of language NAMES) decodes only those, for a caller
    that is going to discard the rest anyway — search, which keeps the
    languages the archive actually holds. None means every language, which is
    what every caller got before this existed.
    """
    # Case matters: ALL-CAPS tokens are initialisms (PM Modi -> पीएम मोदी),
    # so the raw keyword is sent and cached as typed.
    global _down_until
    raw_kw = keyword.strip()
    # `split` changes the answer, so it keys both caches — a joined form
    # resolved without splits must not be served to a caller that wanted them.
    #
    # `langs` keys them for the same reason and it matters MORE: a narrowed
    # answer served to a caller that wanted all of them is silently missing
    # languages, and the miss looks like the corpus not having the word. The
    # key is the sorted set, so two callers asking for the same languages in a
    # different order still share one entry.
    lang_key = ",".join(sorted(langs)) if langs else ""
    key = (raw_kw, split, lang_key, initialisms)
    cache_params = CACHE_PARAMS if split else CACHE_PARAMS + ":nosplit"
    if lang_key:
        cache_params += ":langs=" + lang_key
    # Keyed like `split`: an answer without the derived initialisms must never
    # be served to a caller that wanted them.
    if not initialisms:
        cache_params += ":noini"
    # What is memoised is the TRANSLITERATION ONLY, and translations are
    # merged onto it on every call. They must not be baked in: translate.py
    # answers a cold term with {} and fills its cache in the background, so a
    # merged entry would freeze the translation-free answer for the life of
    # the process — the first search for `prime minister` would poison every
    # later one, and प्रधानमंत्री would never appear no matter how many times
    # it was searched. Merging is a dict lookup once translate.py is warm.
    with _cache_lock:
        hit = _cache.get(key)
    if hit is not None:
        base, source = hit
        return (_merge_translations(base, raw_kw) if translate_ok else base), source

    # Second layer, and the one that survives a restart.
    stored = translit_cache.get("xlit", raw_kw, "", cache_params)
    if stored is not None:
        base = _postprocess(stored)
        with _cache_lock:
            _cache[key] = (base, "indicxlit")
        return (_merge_translations(base, raw_kw) if translate_ok
                else base), "indicxlit"

    raw = None
    if time.monotonic() >= _down_until:
        try:
            params = {"word": raw_kw}
            if not split:
                params["split"] = 0
            if lang_key:
                params["langs"] = lang_key
            if not initialisms:
                params["initialisms"] = 0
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
    # serving degraded variants after the service comes back up. The durable
    # cache stores the RAW beam answer, so translations (cached separately by
    # translate.py, under their own model-stamped params) are merged after it
    # and never baked into the transliteration row.
    if source == "indicxlit":
        translit_cache.put("xlit", raw_kw, "", cache_params, raw)
        with _cache_lock:
            _cache[key] = (result, source)
    return (_merge_translations(result, raw_kw) if translate_ok
            else result), source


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
