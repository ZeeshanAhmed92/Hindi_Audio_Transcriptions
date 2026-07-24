"""English -> Indic transliteration variants.

Primary: the IndicXlit microservice (translit_service/, its own venv on
:5004) which returns top-k candidate spellings per language. Fallback when
the service is down: rule-based indic_transliteration (one canonical form
per script — degraded but functional).
"""
import itertools
import os
import threading

import requests
from indic_transliteration import sanscript

from translit_letters import (WORD_FORMS, acronym_forms, initialisms,
                              is_acronym, number_words)

SERVICE_URL = os.environ.get("TRANSLIT_SERVICE_URL", "http://127.0.0.1:5004").rstrip("/")
TOPK = int(os.environ.get("TRANSLIT_TOPK", "8"))

LANG_SCRIPTS = {
    "hindi":   sanscript.DEVANAGARI,
    "kannada": sanscript.KANNADA,
    "tamil":   sanscript.TAMIL,
    "telugu":  sanscript.TELUGU,
}

_cache = {}
_cache_lock = threading.Lock()


def _strip_joiners(s: str) -> str:
    """Remove zero-width (non-)joiners — invisible, and absent in ASR text."""
    return s.replace("‌", "").replace("‍", "").strip()


VIRAMAS = "्್்్"  # devanagari, kannada, tamil, telugu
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


def variants_for(keyword: str):
    """Returns ({lang: [variant, ...]}, source) where source is
    'indicxlit' or 'rule-based'."""
    # Case matters: ALL-CAPS tokens are initialisms (PM Modi -> पीएम मोदी),
    # so the raw keyword is sent and cached as typed.
    raw_kw = keyword.strip()
    key = raw_kw
    with _cache_lock:
        if key in _cache:
            return _cache[key]

    try:
        r = requests.get(f"{SERVICE_URL}/transliterate",
                         params={"word": raw_kw, "topk": TOPK}, timeout=60)
        r.raise_for_status()
        raw = r.json()
        # IndicXlit appends invisible ZWNJ/ZWJ after final consonants in
        # Dravidian scripts; ASR text never contains them, so they'd break
        # exact substring matching. Strip before storing.
        result = {lang: _conjunct_drops(_expand_stems(_prune_prefixes(list(dict.fromkeys(
                      s for s in (_strip_joiners(v) for v in raw.get(lang, [])) if s)))))
                  for lang in LANG_SCRIPTS}
        source = "indicxlit"
    except Exception:
        # ITRANS is case-sensitive (T=retroflex ट, t=dental त), so the
        # fallback gets the keyword as typed, not lowercased.
        result = _rule_based(raw_kw)
        source = "rule-based"

    # Only cache real IndicXlit results — a cached fallback would keep
    # serving degraded variants after the service comes back up.
    if source == "indicxlit":
        with _cache_lock:
            _cache[key] = (result, source)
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
