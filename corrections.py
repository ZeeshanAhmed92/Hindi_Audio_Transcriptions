"""Show a corrected word next to the spelling it replaced.

A transcript that has been through the word bank reads जीशान where the ASR
wrote जिशान, and nothing on screen says so — the operator checking a clip
against the audio hears the anchor say one thing and reads another, with no
way to tell a correction from a mistranscription. So every display of a
corrected segment carries the original in brackets:

    ...रिपोर्टर जीशान (जिशान) ने बताया...

The brackets are now written into `segments.text` itself, by
`wordbank.replace_word_keeping`, so that the FTS index carries both spellings
and a search for जिशान finds the segment it is printed in. This module is what
is left of the display-time version: a fallback that brackets anything whose
stored text does not already carry its marker.

That is not dead code. It covers the two cases the store cannot:

  - segments corrected before the marker existed, until `wordbank.py backfill`
    has been run over them;
  - any future path that writes a correction without going through
    replace_in_segment.

`annotate` is a no-op the moment the text already reads `correct (wrong)`, so
running it over stored markers cannot nest them.

Both kinds of replacement are covered, because both write an audit row to
name_findings with status='applied': the ones an operator approves on the
Reports page (source 'llm') and the ones the word bank replays unattended on
every new slot (source 'auto', wordbank.record_finding).
"""
import db
import wordbank

# A page of results is at most 100 segments and a segment carries one or two
# corrections, so this is a single indexed lookup on
# UNIQUE(segment_id, wrong_word, correct_word). Status is filtered in Python:
# with it in the WHERE, SQLite prefers idx_findings_status and scans every
# applied finding in the archive instead of seeking the segments asked for.
APPLIED = "applied"


def for_segments(segment_ids):
    """{segment_id: [(wrong, correct), ...]} for the corrections already made.

    Ordered longest-correct-word first so that when two corrections overlap
    (a pair whose corrected form contains another pair's), the longer one is
    bracketed before the shorter one can split it.
    """
    ids = [int(i) for i in dict.fromkeys(segment_ids or []) if i is not None]
    if not ids:
        return {}
    out = {}
    for i in range(0, len(ids), 500):        # SQLITE_MAX_VARIABLE_NUMBER
        chunk = ids[i:i + 500]
        rows = db.query(
            f"""SELECT segment_id, wrong_word, correct_word, status
                FROM name_findings
                WHERE segment_id IN ({','.join(['%s'] * len(chunk))})""", chunk)
        for r in rows:
            if r["status"] != APPLIED or not r["wrong_word"] or not r["correct_word"]:
                continue
            out.setdefault(r["segment_id"], []).append(
                (r["wrong_word"], r["correct_word"]))
    for pairs in out.values():
        pairs.sort(key=lambda p: -len(p[1]))
    return out


def annotate(text, pairs):
    """'... जीशान ...' -> '... जीशान (जिशान) ...'

    Whole-word via wordbank.replace_word, the same routine that made the
    replacement in the first place — so the bracket lands on exactly the words
    that were changed and never inside a longer one (शाह| vs शाहरुख).
    """
    if not text or not pairs:
        return text
    for wrong, correct in pairs:
        if not wrong or not correct or wrong == correct:
            continue
        # Already bracketed: the caller handed back an annotated string, or
        # the anchor really did say both spellings. Either way, adding a
        # second bracket is wrong.
        if f"({wrong})" in text:
            continue
        text, _ = wordbank.replace_word(text, correct, f"{correct} ({wrong})")
    return text


def annotate_rows(rows, fields=("text",), id_key="segment_id"):
    """Add `display_<field>` and `plain_<field>` to each row, in place.

    Separate fields rather than an overwrite: `text` stays the transcript as
    stored, so anything that matches, counts or re-corrects it keeps seeing
    the truth, and only the renderers opt in.

    Two of them because the two readers want opposite things. On screen the
    replaced spelling has to be visible — an operator checking a clip hears
    one word and reads another, and the bracket is what explains that. In an
    exported file it is noise: the file is the transcript, and "महिंद्रा
    (महेंद्र)" in a column of prose is a piece of this system's bookkeeping
    leaking into a deliverable.

    `plain_` is only set on a row that HAS corrections, so an uncorrected
    segment — most of them — costs nothing extra on the wire.
    """
    rows = list(rows or [])
    by_seg = for_segments(r.get(id_key) for r in rows)
    if not by_seg:
        return rows
    for r in rows:
        pairs = by_seg.get(r.get(id_key))
        if not pairs:
            continue
        for f in fields:
            if r.get(f):
                r[f"display_{f}"] = annotate(r[f], pairs)
                r[f"plain_{f}"] = wordbank.strip_markers_all(r[f], pairs)
    return rows


def annotate_one(segment_id, text):
    """One segment's text, bracketed. For the single-segment endpoints."""
    return annotate(text, for_segments([segment_id]).get(segment_id) or [])
