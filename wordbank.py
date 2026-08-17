"""The word bank: approved wrong->right spellings, replayed for free.

A finding the operator approves on the Reports page becomes a word_bank row.
From then on the pair is applied to every newly transcribed segment at ingest
time (apply_to_segments) and, on request, to the whole archive
(retro_apply) — so the paid model is never asked the same question twice.

Every text mutation in the project goes through replace_in_segment() here.
That is deliberate: segments_fts is an external-content FTS5 table with no
triggers, so an UPDATE that doesn't hand FTS the OLD text first leaves the old
spelling MATCH-able forever and corrupts the index's postings (the same trap
db.purge_slot_segments documents). One helper means that discipline cannot
drift between the three callers — approve, ingest, and retro.

Kept separate from llm_review.py so ingest.py can import it without pulling in
the LLM client or anything dashboard-shaped.
"""
import threading
import traceback

import db
import matcher

_lock = threading.Lock()
_pairs = None    # {language: [(wrong, correct, bank_id), ...]}
_stamp = None    # staleness key of the word_bank table

_retro_running = set()
_retro_lock = threading.Lock()


def _log(msg):
    print(f"[wordbank] {msg}", flush=True)


# --------------------------------------------------------------------------
# the shared replace
# --------------------------------------------------------------------------

def replace_word(text, wrong, correct):
    """(new_text, n_replaced) replacing WHOLE-WORD occurrences only.

    Whole-word because the word bank runs unattended: a substring replace of a
    short wrong form would rewrite every longer word containing it. Boundaries
    use matcher._is_word_char so Devanagari matras and the virama count as
    part of the word (शाह| vs शाहरुख) rather than as separators.
    """
    if not text or not wrong or wrong == correct:
        return text, 0
    out, pos, n = [], 0, 0
    while True:
        i = text.find(wrong, pos)
        if i < 0:
            break
        end = i + len(wrong)
        left_ok = i == 0 or not matcher._is_word_char(text[i - 1])
        right_ok = end >= len(text) or not matcher._is_word_char(text[end])
        out.append(text[pos:i])
        if left_ok and right_ok:
            out.append(correct)
            n += 1
        else:
            out.append(wrong)
        pos = end
    if not n:
        return text, 0
    out.append(text[pos:])
    return "".join(out), n


# The replaced spelling is KEPT in the text, in brackets — जीशान (जिशान) —
# rather than painted on at display time. What that buys is search: the FTS
# index holds whatever the text holds, so an operator who remembers the
# broadcast as "Ziishan" finds the segment by typing it, and one who searches
# the right name finds it too. Both spellings are separate FTS tokens because
# the tokenizer's `categories 'L* N* Co Mn Mc'` makes brackets separators.
#
# It also costs something, and the cost is why this was display-only first:
# the stored transcript is no longer a verbatim record of what the ASR emitted
# (the audit copy in name_findings.original_text is), keyword matching now
# sees the misspelling as well as the fix, and anything reading a segment as
# prose — the LLM review — has to strip the markers back out first.
MARKER_FMT = "{correct} ({wrong})"

# Cannot occur in ASR text, so they are safe as masking sentinels.
_MASK = "\x00"
_MASK2 = "\x01"


def marker(wrong, correct):
    return MARKER_FMT.format(correct=correct, wrong=wrong)


def replace_word_keeping(text, wrong, correct):
    """replace_word, but the replaced spelling stays behind in brackets.

    Idempotent by construction: markers this pair already wrote are masked
    before the search runs, so a second sweep cannot bracket its own bracket
    (जीशान (जीशान (जिशान))). It has to be masked rather than skipped —
    `wrong` sits between '(' and ')', neither of which is a word character,
    so it is a perfectly good whole-word match otherwise.

    `(wrong)` is masked on its own as well, whatever precedes it: a marker
    written when the pair's correct_word was spelled differently (the PATCH
    endpoint and a re-approved finding both rewrite correct_word in place)
    would otherwise be re-bracketed — महिंद्रा (महिन्द्रा (महेंद्र)).
    Parentheses only ever enter segment text through markers, the same
    premise corrections.annotate rests on.
    """
    if not text or not wrong or wrong == correct:
        return text, 0
    mark = marker(wrong, correct)
    masked = text.replace(mark, _MASK)
    masked = masked.replace(f"({wrong})", _MASK2)
    out, n = replace_word(masked, wrong, mark)
    return out.replace(_MASK2, f"({wrong})").replace(_MASK, mark), n


def strip_markers(text, pairs):
    """'जीशान (जिशान)' -> 'जीशान'. For readers that need prose, not history."""
    for wrong, correct in pairs or []:
        mark = marker(wrong, correct)
        if mark in text:
            text = text.replace(mark, correct)
    return text


def replace_in_segment(con, seg_id, old_text, corrected_text, wrong, correct):
    """Rewrite one segment in place, keeping the FTS index consistent.

    Returns (new_text, n) — n is 0 when the word isn't there as a whole word
    (or every occurrence is already corrected), in which case nothing is
    written. Caller commits.
    """
    new_text, n = replace_word_keeping(old_text, wrong, correct)
    if not n:
        return old_text, 0
    con.execute("UPDATE segments SET text=%s WHERE id=%s", (new_text, seg_id))
    # The corrected copy is matched by the alerts pipeline too, so a name
    # fixed in one copy and not the other would still alert on the
    # misspelling. Not
    # FTS-indexed, so a plain UPDATE is enough.
    if corrected_text:
        fixed, cn = replace_word_keeping(corrected_text, wrong, correct)
        if cn:
            con.execute("UPDATE segments SET corrected_text=%s WHERE id=%s",
                        (fixed, seg_id))
    return new_text, n


def record_finding(con, seg, wrong, correct, source, entity_type=None,
                   original_text=None, provider="wordbank"):
    """Audit row for a replacement that has already been applied.

    INSERT OR IGNORE on (segment_id, wrong_word, correct_word): re-running a
    retro sweep, or a pair that fires twice on the same segment, must not
    accumulate duplicate history.
    """
    now = db.now_iso()
    cur = con.execute(
        """INSERT INTO name_findings
             (segment_id, slot_id, channel_slug, air_time, language,
              wrong_word, correct_word, entity_type, source, provider,
              status, original_text, created_at, reviewed_at, applied_at)
           VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,'applied',%s,%s,%s,%s)
               ON CONFLICT DO NOTHING""",
        (seg["id"], seg["slot_id"], seg["channel_slug"], seg["air_time"],
         seg["language"], wrong, correct, entity_type, source, provider,
         original_text, now, now, now))
    return cur.rowcount


# --------------------------------------------------------------------------
# pair cache
# --------------------------------------------------------------------------

def _current_stamp():
    row = db.query("SELECT COUNT(*) AS n, COALESCE(MAX(id),0) AS m, "
                   "COALESCE(MAX(updated_at),'') AS u FROM word_bank "
                   "WHERE enabled=1", one=True)
    # MAX(updated_at) as well as the usual (COUNT, MAX(id)): editing a pair's
    # correct_word or disabling it changes neither of the other two.
    return (row["n"], row["m"], row["u"])


def pairs_for(language):
    """[(wrong, correct, bank_id, entity_type)] for one language, longest
    wrong form first so a specific pair wins over a shorter overlapping one."""
    global _pairs, _stamp
    stamp = _current_stamp()
    with _lock:
        if _pairs is None or _stamp != stamp:
            fresh = {}
            for r in db.query("SELECT id, language, wrong_word, correct_word, "
                              "entity_type FROM word_bank WHERE enabled=1"):
                fresh.setdefault(r["language"], []).append(
                    (r["wrong_word"], r["correct_word"], r["id"],
                     r["entity_type"]))
            for rows in fresh.values():
                rows.sort(key=lambda p: -len(p[0]))
            _pairs, _stamp = fresh, stamp
        return _pairs.get(language, [])


def invalidate():
    global _stamp
    with _lock:
        _stamp = None


# --------------------------------------------------------------------------
# ingest-time replay
# --------------------------------------------------------------------------

def apply_to_segments(inserted, language):
    """Apply every enabled pair to a freshly transcribed slot's segments.

    `inserted` is ingest's [(segment_id, text), ...]. Returns how many
    replacements were made. Cheap and silent when the bank is empty, which is
    the normal case until an operator approves something.
    """
    pairs = pairs_for(language)
    if not pairs or not inserted:
        return 0
    ids = [int(i) for i, _ in inserted]
    qs = ",".join(["%s"] * len(ids))
    rows = db.query(
        f"""SELECT seg.id, seg.text, seg.corrected_text, seg.slot_id,
                   sl.channel_slug, sl.language,
                   to_char((sl.air_time)::timestamp + make_interval(secs => trunc((seg.start_sec)::numeric)::int), 'YYYY-MM-DD HH24:MI:SS') AS air_time
            FROM segments seg JOIN slots sl ON sl.id = seg.slot_id
            WHERE seg.id IN ({qs})""", ids)
    total, hit_ids = 0, {}
    con = db.get_con()
    try:
        for seg in rows:
            text, corrected = seg["text"], seg["corrected_text"]
            for wrong, correct, bank_id, etype in pairs:
                if wrong not in text:
                    continue
                new_text, n = replace_in_segment(con, seg["id"], text,
                                                 corrected, wrong, correct)
                if not n:
                    continue
                record_finding(con, seg, wrong, correct, "auto",
                               entity_type=etype, original_text=text)
                text, corrected = new_text, None
                total += n
                hit_ids[bank_id] = hit_ids.get(bank_id, 0) + n
        for bank_id, n in hit_ids.items():
            con.execute("UPDATE word_bank SET auto_applied_count = "
                        "auto_applied_count + %s WHERE id=%s", (n, bank_id))
        con.commit()
    finally:
        con.close()
    return total


# --------------------------------------------------------------------------
# retro sweep
# --------------------------------------------------------------------------

def retro_running(bank_id=None):
    with _retro_lock:
        return bank_id in _retro_running if bank_id else set(_retro_running)


def _record_retro_run(bank_id, replacements, segments, error):
    """Stamp the outcome of one sweep onto the pair.

    Separate from retro_applied_count, which is a running total: 0 there means
    either "never swept" or "swept, nothing to change", and the page has to be
    able to say which. Best-effort — a failed sweep must not fail again trying
    to write down that it failed.
    """
    try:
        db.execute("""UPDATE word_bank SET retro_last_at=%s, retro_last_count=%s,
                        retro_last_segments=%s, retro_last_error=%s WHERE id=%s""",
                   (db.now_iso(), replacements, segments,
                    (error or "")[:500] or None, bank_id))
    except Exception:
        _log("could not record retro outcome:\n" + traceback.format_exc())


def retro_apply(bank_id):
    """Apply one approved pair to the whole archive. Runs in a background
    thread (dashboard.py's retro_match pattern).

    Deliberately manual, not automatic on approval: the LLM flags a spelling
    in one sentence, and the same string can be a legitimate word somewhere
    else in 110k segments. Every rewrite writes an audit finding carrying the
    original segment text, so a sweep is reversible.
    """
    with _retro_lock:
        if bank_id in _retro_running:
            return 0
        _retro_running.add(bank_id)
    try:
        bank = db.query("SELECT * FROM word_bank WHERE id=%s", (bank_id,), one=True)
        if not bank:
            return 0
        wrong, correct = bank["wrong_word"], bank["correct_word"]
        # LIKE prefilter, boundary check in Python: a full scan of ~110k rows
        # is subsecond, and unlike FTS MATCH it has no tokenizer edge cases.
        # The real filter is replace_in_segment's whole-word rule.
        cands = db.query(
            """SELECT seg.id, seg.slot_id, sl.channel_slug, sl.language,
                      to_char((sl.air_time)::timestamp + make_interval(secs => trunc((seg.start_sec)::numeric)::int), 'YYYY-MM-DD HH24:MI:SS') AS air_time
               FROM segments seg JOIN slots sl ON sl.id = seg.slot_id
               WHERE sl.language = %s AND seg.text ILIKE %s""",
            (bank["language"], f"%{wrong}%"))
        total, changed = 0, 0
        con = db.get_con()
        try:
            for i, seg in enumerate(cands):
                # Re-read inside the loop: a redo job may have purged the slot
                # since the candidate list was built.
                row = con.execute("SELECT text, corrected_text FROM segments "
                                  "WHERE id=%s", (seg["id"],)).fetchone()
                if not row:
                    continue
                old = row["text"]
                _, n = replace_in_segment(con, seg["id"], old,
                                          row["corrected_text"], wrong, correct)
                if not n:
                    continue
                record_finding(con, seg, wrong, correct, "retro",
                               entity_type=bank["entity_type"],
                               original_text=old)
                total += n
                changed += 1
                if i % 200 == 0:
                    con.commit()   # keep write transactions short under WAL
            if total:
                con.execute("UPDATE word_bank SET retro_applied_count = "
                            "retro_applied_count + %s, updated_at=%s WHERE id=%s",
                            (total, db.now_iso(), bank_id))
            con.commit()
        finally:
            con.close()
        _log(f"retro '{wrong}' -> '{correct}': {total} replacement(s) in "
             f"{changed} segment(s), from {len(cands)} candidate(s)")
        _record_retro_run(bank_id, total, changed, None)
        return total
    except Exception as exc:
        _log("retro error:\n" + traceback.format_exc())
        _record_retro_run(bank_id, 0, 0, f"{type(exc).__name__}: {exc}")
        return 0
    finally:
        with _retro_lock:
            _retro_running.discard(bank_id)


# --------------------------------------------------------------------------
# one-time backfill
# --------------------------------------------------------------------------

def backfill_markers():
    """Bracket the replaced spelling into segments corrected BEFORE the text
    started keeping it — otherwise those stay unsearchable by the old
    spelling forever, since retro cannot find a word it already removed.

    Driven by name_findings, the audit trail every replacement writes, so it
    reaches word-bank and Reports-approved corrections alike. Idempotent: a
    segment that already carries the marker is left alone.

    Brackets EVERY whole-word occurrence of the corrected spelling in the
    segment, which is what corrections.annotate has always shown on screen —
    this stores what was already displayed rather than changing it.
    """
    findings = db.query(
        """SELECT DISTINCT f.segment_id, f.wrong_word, f.correct_word
           FROM name_findings f JOIN segments s ON s.id = f.segment_id
           WHERE f.status='applied' AND f.wrong_word <> '' AND f.correct_word <> ''
             AND f.wrong_word <> f.correct_word""")
    segs, done = {}, 0
    for f in findings:
        segs.setdefault(f["segment_id"], []).append(
            (f["wrong_word"], f["correct_word"]))
    con = db.get_con()
    try:
        for seg_id, pairs in segs.items():
            row = con.execute("SELECT text, corrected_text FROM segments "
                              "WHERE id=%s", (seg_id,)).fetchone()
            if not row:
                continue
            old, text = row["text"], row["text"]
            corrected = row["corrected_text"]
            # Longest corrected form first, so an overlapping pair cannot land
            # its bracket inside another pair's word — corrections.for_segments
            # orders the display the same way for the same reason.
            for wrong, correct in sorted(pairs, key=lambda p: -len(p[1])):
                mark = marker(wrong, correct)
                masked = text.replace(mark, _MASK)
                text, _ = replace_word(masked, correct, mark)
                text = text.replace(_MASK, mark)
                if corrected:
                    cmask = corrected.replace(mark, _MASK)
                    corrected, _ = replace_word(cmask, correct, mark)
                    corrected = corrected.replace(_MASK, mark)
            if text == old:
                continue
            con.execute("UPDATE segments SET text=%s, corrected_text=%s WHERE id=%s",
                        (text, corrected, seg_id))
            done += 1
            if done % 200 == 0:
                con.commit()
        con.commit()
    finally:
        con.close()
    _log(f"backfill: {done} of {len(segs)} corrected segment(s) now keep the "
         f"replaced spelling")
    return done


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1 and sys.argv[1] == "backfill":
        backfill_markers()
    else:
        print("usage: python wordbank.py backfill")
