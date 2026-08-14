"""Word-level diffing of an (original, corrected) transcript pair.

`diff_words` turns such a pair into the per-word substitution records that
make a correction auditable and revertible — original->corrected with the
word position. The verbatim original is always retained in `segments.text`,
so revert never depends on this log being lossless.

This module used to also hold the client for a ByT5 correction service that
rewrote garbled Hindi ASR inline during ingest. That service was never
shipped: measured on this corpus it fixed orthography and acronyms but no
actual garbles, and it wrote to zero of the 787k segments before it was
removed. The consumers of `segments.corrected_text` today are the word bank
(wordbank.py) and the human-approved name-correction loop (llm_review.py),
both of which produce their corrected copy directly.
"""
import difflib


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
    difflib opcodes so a corrector's occasional word split/merge/reorder
    still yields sensible records:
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
