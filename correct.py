"""ASR-correction client (Hindi-only) for the ByT5 correction service.

The byt5_correction_service (own venv, :5007) rewrites garbled Hindi ASR
output toward canonical text. The ingest pipeline stores that corrected copy
alongside the original and the matcher runs on BOTH, so correction is
strictly additive — the original is always matched, so a bad rewrite can
never drop an existing alert.

Correction is HINDI-ONLY: the byte-level ByT5 rewrites other Indic scripts
toward Devanagari (measured this session), so `correct_texts` returns the
input unchanged for any language != "hindi". It also returns the input
unchanged when disabled or when the service is unreachable (graceful
fallback, mirroring transliterate.py's rule-based fallback).

`diff_words` turns an (original, corrected) pair into the per-word
substitution records that populate the correction dictionary
(`segment_corrections`) — original->corrected with the word position, so a
correction is auditable and revertible. The verbatim original is always
retained in `segments.text`, so revert never depends on this log being
lossless.
"""
import difflib
import os

import requests

SERVICE_URL = os.environ.get(
    "CORRECTION_SERVICE_URL", "http://127.0.0.1:5007").rstrip("/")
ENABLED = os.environ.get("CORRECTION_ENABLED", "1") == "1"
TIMEOUT = int(os.environ.get("CORRECTION_TIMEOUT", "120"))
# Only Hindi is corrected (see module docstring).
CORRECT_LANGS = {"hindi"}


def correct_texts(texts, language):
    """Return a corrected copy of `texts` (a list), aligned 1:1. Falls back
    to the input unchanged when correction is disabled, the language is not
    correctable, `texts` is empty, or the service errors/times out."""
    texts = list(texts)
    if not ENABLED or language not in CORRECT_LANGS or not texts:
        return texts
    try:
        r = requests.post(f"{SERVICE_URL}/correct",
                          json={"texts": texts}, timeout=TIMEOUT)
        r.raise_for_status()
        out = r.json().get("corrected")
    except Exception:
        return texts
    # Defensive: only accept a same-length list; never drop a segment.
    if not isinstance(out, list) or len(out) != len(texts):
        return texts
    return [(c if isinstance(c, str) and c.strip() else t)
            for t, c in zip(texts, out)]


def _char_starts(words, text):
    """Char offset of each whitespace-split word within text (best-effort:
    scans forward, so it is correct for the standard single-space join)."""
    starts, pos = [], 0
    for w in words:
        i = text.find(w, pos)
        if i < 0:
            i = pos
        starts.append(i)
        pos = i + len(w)
    return starts


def diff_words(original, corrected):
    """Word-level substitutions between original and corrected as a list of
    dicts: {word_index, char_start, original_word, corrected_word}.

    word_index / char_start locate the change in the ORIGINAL text. Uses
    difflib opcodes so ByT5's occasional word split/merge/reorder still
    yields sensible records:
      - replace: emit paired words; extra words on either side are recorded
        against the overlapping original index (or a '' counterpart).
      - delete:  corrected_word = '' (word removed).
      - insert:  original_word = '' at the insertion point.
    """
    o_words = original.split()
    c_words = corrected.split()
    if o_words == c_words:
        return []
    starts = _char_starts(o_words, original)
    recs = []

    def add(oi, ow, cw):
        if ow == cw:
            return
        recs.append({
            "word_index": oi,
            "char_start": starts[oi] if 0 <= oi < len(starts) else None,
            "original_word": ow,
            "corrected_word": cw,
        })

    sm = difflib.SequenceMatcher(a=o_words, b=c_words, autojunk=False)
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == "equal":
            continue
        if tag == "replace":
            span = max(i2 - i1, j2 - j1)
            for k in range(span):
                oi = i1 + k
                ow = o_words[oi] if oi < i2 else ""
                cw = c_words[j1 + k] if j1 + k < j2 else ""
                add(min(oi, i2 - 1) if i2 > i1 else i1, ow, cw)
        elif tag == "delete":
            for oi in range(i1, i2):
                add(oi, o_words[oi], "")
        elif tag == "insert":
            oi = min(i1, len(o_words) - 1) if o_words else 0
            for k in range(j1, j2):
                add(oi, "", c_words[k])
    return recs
