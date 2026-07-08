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

from translit_letters import acronym_forms, is_acronym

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


def _expand_stems(variants):
    """Dravidian case suffixes replace a word-final virama (பாகிஸ்தான் ->
    பாகிஸ்தானின்), so a virama-final variant also gets its bare stem, which
    substring-matches every inflected form."""
    out = []
    for v in variants:
        out.append(v)
        if v and v[-1] in VIRAMAS and len(v) > 3:
            out.append(v[:-1])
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
        result = {lang: _expand_stems(list(dict.fromkeys(
                      _strip_joiners(v) for v in raw.get(lang, []))))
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
                    per_tok.append([v] if v and v != tok else [])
            if not per_tok or any(not p for p in per_tok):
                out[lang] = []
                continue
            combos = itertools.product(*per_tok)
            out[lang] = list(dict.fromkeys(" ".join(c) for c in combos))[:4]
        except Exception:
            out[lang] = []
    return out
