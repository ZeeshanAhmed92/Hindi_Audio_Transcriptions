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

Pairs also arrive in bulk, from a spreadsheet: template_bytes() writes the
four-column Excel template and import_pairs() reads a filled-in one back
(see the "Excel template + bulk import" section at the foot of this file).
Every row names its own language; there is no file-wide one.

Kept separate from llm_review.py so ingest.py can import it without pulling in
the LLM client or anything dashboard-shaped.
"""
import csv
import hashlib
import io
import threading
import time
import traceback

import db
import languages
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


def strip_markers_all(text, pairs):
    """strip_markers, and then anything it could not reach.

    The pairwise form only removes a marker that still reads exactly
    "correct (wrong)", and two corrections landing on the same word do not
    leave one. Real example from the archive: शारें -> शेयर wrote
    "शेयर (शारें)", then शेयर -> शव rewrote the head of it, leaving

        शव (शेयर) (शारें)

    which matches neither pair's marker. So after the exact pass, any bracketed
    spelling that IS one of this segment's known wrong words is dropped
    wherever it sits — precise, because it only ever removes a word the audit
    trail says was replaced here, and never a parenthesis that came from
    somewhere else.

    Whitespace is re-joined at the end: removing a bracket from the middle of a
    sentence otherwise leaves the double space behind it.
    """
    if not text:
        return text
    text = strip_markers(text, pairs)
    for wrong, _correct in pairs or []:
        if wrong:
            text = text.replace(f" ({wrong})", "").replace(f"({wrong})", "")
    return " ".join(text.split())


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

    Effectively INSERT OR IGNORE on (segment_id, wrong_word, correct_word):
    re-running a retro sweep, or a pair that fires twice on the same segment,
    must not accumulate duplicate history — and must not overwrite the
    original_text of the FIRST application with text that is already corrected,
    which is the audit copy an undo restores from.

    The one exception is a finding this pair has since undone. Its row is not
    history to protect, it is a tombstone, and without the DO UPDATE below a
    pair that was reverted and then deliberately applied again would rewrite
    the transcripts while the page went on reporting it had touched nothing.
    """
    now = db.now_iso()
    cur = con.execute(
        """INSERT INTO name_findings
             (segment_id, slot_id, channel_slug, air_time, language,
              wrong_word, correct_word, entity_type, source, provider,
              status, original_text, created_at, reviewed_at, applied_at)
           VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,'applied',%s,%s,%s,%s)
               ON CONFLICT (segment_id, wrong_word, correct_word) DO UPDATE
                  SET status='applied', source=excluded.source,
                      original_text=excluded.original_text,
                      reviewed_at=excluded.reviewed_at,
                      applied_at=excluded.applied_at
                WHERE name_findings.status='reverted'""",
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
# undo
# --------------------------------------------------------------------------
#
# A sweep rewrites transcripts across the whole archive with nobody watching,
# and two of them in this project's history should not have run: महेंद्र ->
# महिंद्रा turned a person into a company in 46 segments, and की -> पी rewrote
# 395,847. Both are still standing, because taking one back meant hand-writing
# SQL against a table of 1.2M rows and nobody wanted to be the one to try.
#
# Undo is possible at all because every replacement writes a name_findings row
# carrying original_text — the segment exactly as it read before. Two ways back
# out, and which one is used is decided per segment:
#
#   exact     re-apply the pair to original_text; if the result is character-
#             for-character what the segment says now, then nothing else has
#             touched it since and original_text can simply be put back.
#   surgical  otherwise some other pair has edited the same segment in the
#             meantime. Restoring original_text wholesale would silently undo
#             that pair's work too, so instead only THIS pair's own marker is
#             unwound: "महिंद्रा (महेंद्र)" -> "महेंद्र", leaving every other
#             word in the segment exactly as it stands.
#
# The findings are marked 'reverted' rather than deleted: they are the record
# that this happened, and 'reverted' drops out of every status='applied' count
# on its own, so "In transcripts" falls back to 0 without a second write.


_UNDO_BATCH = 500

_undo_running = {}       # bank_id -> {"done": n, "total": n}


def undo_running(bank_id=None):
    with _retro_lock:
        if bank_id is None:
            return {k: dict(v) for k, v in _undo_running.items()}
        v = _undo_running.get(bank_id)
        return dict(v) if v else None


def undo_pair(bank_id, disable=True, since=None, sources=None):
    """Put back every transcript this pair rewrote.

    `since`/`sources` narrow it to one sweep (applied_at >= since, source in
    sources); by default it takes back everything the pair has ever done.
    `disable` also switches the pair off — otherwise the next transcript to
    arrive is corrected with the pair that was just decided against.

    Batched, because the pair this exists for touched 395,860 segments: a
    read and a write per finding is ~800,000 round trips, and at that size the
    round trips are the entire cost. Reads come back 500 segments at a time and
    the writes go out through execute_batch.
    """
    bank = db.query("SELECT * FROM word_bank WHERE id=%s", (bank_id,), one=True)
    if not bank:
        return {"ok": False, "error": "not found"}
    wrong, correct = bank["wrong_word"], bank["correct_word"]
    mark = marker(wrong, correct)

    sql = ["""SELECT id, segment_id, original_text FROM name_findings
               WHERE status='applied' AND language=%s AND wrong_word=%s
                 AND correct_word=%s"""]
    args = [bank["language"], wrong, correct]
    if since:
        sql.append("AND applied_at >= %s")
        args.append(since)
    if sources:
        sql.append("AND source = ANY(%s)")
        args.append(list(sources))
    sql.append("ORDER BY id")
    findings = db.query(" ".join(sql), args)

    with _retro_lock:
        _undo_running[bank_id] = {"done": 0, "total": len(findings)}
    exact = surgical = stale = 0
    con = db.get_con()
    try:
        for at in range(0, len(findings), _UNDO_BATCH):
            batch = findings[at:at + _UNDO_BATCH]
            now = db.now_iso()
            segs = {r["id"]: r for r in con.execute(
                "SELECT id, text, corrected_text FROM segments WHERE id = ANY(%s)",
                ([f["segment_id"] for f in batch],)).fetchall()}
            texts, correcteds = [], []
            for f in batch:
                row = segs.get(f["segment_id"])
                if not row:
                    stale += 1
                    continue
                cur, orig, new, kind = row["text"], f["original_text"], None, None
                if orig:
                    expect, _ = replace_word_keeping(orig, wrong, correct)
                    if expect == cur:
                        new, kind = orig, "exact"
                if new is None:
                    if mark not in cur:
                        # Nothing of this pair's is in the segment any more —
                        # a re-transcribe, or an overlapping pair swallowed it.
                        stale += 1
                        continue
                    new, kind = cur.replace(mark, wrong), "surgical"
                if new == cur:
                    continue
                texts.append((new, f["segment_id"]))
                # corrected_text has no stored original of its own, so it is
                # always unwound the surgical way.
                if row["corrected_text"] and mark in row["corrected_text"]:
                    correcteds.append((row["corrected_text"].replace(mark, wrong),
                                       f["segment_id"]))
                if kind == "exact":
                    exact += 1
                else:
                    surgical += 1
            con.executemany("UPDATE segments SET text=%s WHERE id=%s", texts)
            con.executemany("UPDATE segments SET corrected_text=%s WHERE id=%s",
                            correcteds)
            con.executemany("UPDATE name_findings SET status='reverted', "
                            "reviewed_at=%s WHERE id=%s",
                            [(now, f["id"]) for f in batch])
            con.commit()
            with _retro_lock:
                if bank_id in _undo_running:
                    _undo_running[bank_id]["done"] = at + len(batch)
        now = db.now_iso()
        changed = exact + surgical
        # The running totals are only meaningful to zero when EVERYTHING this
        # pair did has been taken back. A sweep-scoped undo leaves the ingest
        # corrections standing, so its counters have to stand too.
        whole = not since and not sources
        con.execute(
            f"""UPDATE word_bank SET retro_undone_at=%s, retro_undone_count=%s,
                    {"retro_applied_count=0, auto_applied_count=0," if whole else ""}
                    enabled = CASE WHEN %s THEN 0 ELSE enabled END,
                    updated_at=%s
               WHERE id=%s""",
            (now, changed, bool(disable), now, bank_id))
        con.commit()
    finally:
        con.close()
        with _retro_lock:
            _undo_running.pop(bank_id, None)
    invalidate()
    _log(f"undo '{wrong}' -> '{correct}': {changed} segment(s) put back "
         f"({exact} exact, {surgical} surgical, {stale} already gone)"
         + (", pair disabled" if disable else ""))
    return {"ok": True, "id": bank_id, "wrong": wrong, "correct": correct,
            "segments": changed, "exact": exact, "surgical": surgical,
            "stale": stale, "findings": len(findings), "disabled": bool(disable)}


# --------------------------------------------------------------------------
# sweep every pair
# --------------------------------------------------------------------------
#
# One pair at a time was enough while pairs arrived one at a time. They now
# arrive two hundred at a time from a spreadsheet, and "press Apply to past on
# each row" is not an instruction anybody follows to the end.
#
# Sequential, not parallel: each pair is a full scan of its language's
# segments (~1.5s over 883k Hindi rows, measured), and running them at once
# would have several threads rewriting the same segment from different
# directions. Sequential also means the progress readout is honest and cancel
# lands between pairs rather than in the middle of one.

_bulk_lock = threading.Lock()
# One dict for both directions. `undoing` says which way the run in progress is
# going; the sweep's own totals are kept separate from the undo's so the
# summary still reads "1,204 chunks changed" after they have been put back.
_bulk = {"running": False, "undoing": False, "cancel": False, "total": 0,
         "done": 0, "current": None, "replacements": 0, "segments": 0,
         "errors": [], "started_at": None, "finished_at": None, "swept": [],
         "undone_at": None, "undone_segments": 0}


def bulk_state():
    with _bulk_lock:
        return dict(_bulk, errors=list(_bulk["errors"]), swept=list(_bulk["swept"]))


def _bulk_worker(ids):
    try:
        for bid in ids:
            with _bulk_lock:
                if _bulk["cancel"]:
                    break
            row = db.query("SELECT wrong_word, correct_word FROM word_bank "
                           "WHERE id=%s", (bid,), one=True)
            if not row:                       # deleted while we were queued
                with _bulk_lock:
                    _bulk["done"] += 1
                continue
            with _bulk_lock:
                _bulk["current"] = {"id": bid, "wrong": row["wrong_word"],
                                    "correct": row["correct_word"]}
            n = retro_apply(bid)
            after = db.query("""SELECT retro_last_segments, retro_last_error
                                  FROM word_bank WHERE id=%s""", (bid,), one=True) or {}
            segs = after.get("retro_last_segments") or 0
            with _bulk_lock:
                _bulk["done"] += 1
                _bulk["replacements"] += n or 0
                _bulk["segments"] += segs
                if after.get("retro_last_error"):
                    _bulk["errors"].append({"id": bid, "wrong": row["wrong_word"],
                                            "error": after["retro_last_error"]})
                elif segs:
                    _bulk["swept"].append({"id": bid, "wrong": row["wrong_word"],
                                           "correct": row["correct_word"],
                                           "segments": segs})
    except Exception:
        _log("bulk sweep error:\n" + traceback.format_exc())
        with _bulk_lock:
            _bulk["errors"].append({"id": None, "wrong": "",
                                    "error": "the sweep stopped early"})
    finally:
        with _bulk_lock:
            _bulk["running"] = False
            _bulk["current"] = None
            _bulk["finished_at"] = db.now_iso()


def start_bulk_retro():
    """Sweep every enabled pair through the archive. (count, error)."""
    ids = [r["id"] for r in db.query(
        "SELECT id FROM word_bank WHERE enabled=1 ORDER BY id")]
    if not ids:
        return 0, "there are no enabled pairs to apply"
    with _bulk_lock:
        if _bulk["running"]:
            return 0, "a sweep is already running"
        _bulk.update(running=True, cancel=False, total=len(ids), done=0,
                     current=None, replacements=0, segments=0, errors=[],
                     started_at=db.now_iso(), finished_at=None, swept=[],
                     undone_at=None)
    threading.Thread(target=_bulk_worker, args=(ids,), daemon=True).start()
    return len(ids), None


def cancel_bulk_retro():
    """Stop after the pair now running. The ones already swept stay swept —
    that is what Undo this sweep is for."""
    with _bulk_lock:
        if not _bulk["running"]:
            return False
        _bulk["cancel"] = True
        return True


def undo_bulk_retro():
    """Take back exactly what the last sweep changed.

    Scoped to that run — source='retro' and applied_at at or after it started —
    so a pair that had also been correcting new transcripts for a month keeps
    those corrections. The pairs stay enabled: the sweep was the mistake, not
    the pairs. Anything else is the per-pair Undo, which does switch them off.
    """
    state = bulk_state()
    out, total = [], 0
    try:
        for p in state["swept"]:
            r = undo_pair(p["id"], disable=False, since=state["started_at"],
                          sources=("retro",))
            if r.get("ok"):
                out.append(r)
                total += r["segments"]
            with _bulk_lock:
                _bulk["done"] += 1
                _bulk["undone_segments"] += r.get("segments", 0)
                _bulk["current"] = {"id": p["id"], "wrong": p["wrong"],
                                    "correct": p["correct"]}
    finally:
        with _bulk_lock:
            _bulk.update(running=False, undoing=False, current=None,
                         undone_at=db.now_iso())
    _log(f"bulk undo: {total} segment(s) put back across {len(out)} pair(s)")
    return {"pairs": len(out), "segments": total, "detail": out}, None


def start_bulk_undo():
    """Undo the last sweep in the background. (pairs, error).

    Backgrounded for the same reason the sweep is: it walks every pair the run
    touched, and one of those can carry hundreds of thousands of findings.
    """
    state = bulk_state()
    if state["running"]:
        return 0, ("the sweep is still running" if not state.get("undoing")
                   else "the undo is already running")
    if not state["swept"]:
        return 0, "the last sweep changed nothing to undo"
    if state["undone_at"]:
        return 0, "that sweep has already been undone"
    with _bulk_lock:
        _bulk.update(running=True, undoing=True, cancel=False,
                     total=len(_bulk["swept"]), done=0, undone_segments=0,
                     current=None, finished_at=None)
    threading.Thread(target=undo_bulk_retro, daemon=True).start()
    return len(state["swept"]), None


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


# --------------------------------------------------------------------------
# Excel template + bulk import
# --------------------------------------------------------------------------
#
# Until now a pair could only be born on the Reports page: the LLM flags a
# spelling, an operator reads it against the chunk it came from, approves, and
# one row appears. That is the careful path and it stays. It is also one row at
# a time, and a list of two hundred known ASR manglings prepared away from the
# dashboard had no way in at all.
#
# So: a fixed three-column sheet, the columns the operator asked for and no
# others. Wrong Spelling, Correct Spelling, English Spelling. Everything else a
# word_bank row needs is either supplied once for the whole file (language) or
# defaulted (enabled, entity_type), because a column that must be filled in
# identically on every line is a column that gets filled in wrong.
#
# The import is a two-step: the same file is posted once to be READ and once to
# be WRITTEN, and nothing is written until the operator has seen what the read
# found. That is not ceremony. An enabled pair rewrites every transcript that
# arrives afterwards, unattended, and this project has already had one pair
# rewrite 395,847 segments before anyone noticed — a preview is the cheapest
# place to catch that, and the only one that costs nothing to ignore.

TEMPLATE_FILENAME = "word-bank-template.xlsx"
TEMPLATE_SHEET = "Word Bank"
TEMPLATE_HEADERS = ("Wrong Spelling", "Correct Spelling", "English Spelling",
                    "Language")

# Raised from 5,000 when a 34,670-row sheet arrived: the old cap read the first
# 5,000 rows and dropped the rest without a word. The preview now says so when
# it has to cut a file short.
IMPORT_MAX_ROWS = 50000
IMPORT_MAX_BYTES = 8 * 1024 * 1024
_MAX_COLS = 30              # a pasted sheet trails empty columns; stop reading
_HEADER_SCAN_ROWS = 15      # how far down to look for the header row

# One character is never safe to replace corpus-wide as a whole word; two is
# where the known damage happened (की -> पी), so two is warned about and left
# to the operator.
MIN_WRONG_LEN = 2
SHORT_WRONG_LEN = 3

# What the header row may say. Deliberately generous — the sheet comes back
# from a spreadsheet that has been copied, renamed and re-saved, and refusing
# "Wrong" because the template said "Wrong Spelling" would be a wasted trip.
_HEADER_ALIASES = {
    "wrong spelling": "wrong", "wrong": "wrong", "wrong word": "wrong",
    "wrong_word": "wrong", "incorrect": "wrong", "incorrect spelling": "wrong",
    "asr spelling": "wrong", "galat": "wrong",
    "correct spelling": "correct", "correct": "correct",
    "correct word": "correct", "correct_word": "correct",
    "right spelling": "correct", "right": "correct", "sahi": "correct",
    "english spelling": "english", "english": "english",
    "english word": "english", "english_spelling": "english",
    "roman": "english", "roman spelling": "english", "transliteration": "english",
    "language": "language", "lang": "language",
}


class BadUpload(Exception):
    """The file could not be read at all — wrong format, no header row."""


def _clean(v):
    """One cell as a comparable string.

    Excel hands back floats and datetimes for anything that looks numeric, and
    a sheet pasted from a chat window carries non-breaking spaces and the odd
    zero-width space. Both would make a word that looks identical on screen
    fail to match a single segment. ZWJ/ZWNJ are left alone — they are real
    Devanagari conjunct controls, not stray whitespace.
    """
    if v is None or isinstance(v, bool):
        return ""
    if isinstance(v, float):
        s = str(int(v)) if v.is_integer() else repr(v)
    else:
        s = str(v)
    s = s.replace("\u00a0", " ").replace("\u200b", "").replace("\ufeff", "")
    return " ".join(s.split())


def _sheets_from_xlsx(data):
    try:
        import openpyxl
    except ImportError:
        raise BadUpload("openpyxl is not installed on the server, so .xlsx "
                        "files cannot be read. Save the sheet as CSV, or run "
                        "pip install openpyxl.")
    try:
        wb = openpyxl.load_workbook(io.BytesIO(data), read_only=True,
                                    data_only=True)
    except Exception as exc:
        raise BadUpload(f"not a readable .xlsx file ({type(exc).__name__})")
    out = []
    try:
        for ws in wb.worksheets:
            grid, n = [], 0
            for row in ws.iter_rows(values_only=True):
                grid.append([_clean(c) for c in row[:_MAX_COLS]])
                n += 1
                if n > IMPORT_MAX_ROWS + _HEADER_SCAN_ROWS:
                    break
            out.append((ws.title, grid))
    finally:
        wb.close()
    return out


def _sheets_from_csv(data):
    for enc in ("utf-8-sig", "utf-16", "cp1252"):
        try:
            text = data.decode(enc)
            break
        except UnicodeDecodeError:
            continue
    else:
        raise BadUpload("the file is not text this server can decode — save "
                        "it as UTF-8 CSV or as .xlsx")
    sample = text[:4096]
    try:
        dialect = csv.Sniffer().sniff(sample, delimiters=",;\t|")
    except csv.Error:
        dialect = csv.excel
    grid = [[_clean(c) for c in row[:_MAX_COLS]]
            for row in csv.reader(io.StringIO(text), dialect)]
    return [("CSV", grid[:IMPORT_MAX_ROWS + _HEADER_SCAN_ROWS])]


def _header_map(grid):
    """(header_row_index, {column_index: field}) or None if this sheet has no
    header. A sheet is only usable if it names both spellings — English alone
    is not a correction."""
    for i, row in enumerate(grid[:_HEADER_SCAN_ROWS]):
        cols = {}
        for j, cell in enumerate(row):
            field = _HEADER_ALIASES.get(cell.strip().lower().replace("-", " "))
            if field and field not in cols.values():
                cols[j] = field
        if "wrong" in cols.values() and "correct" in cols.values():
            return i, cols
    return None


def parse_upload(data, filename=""):
    """[{row, wrong, correct, english, language}] from an .xlsx or .csv upload."""
    return _parse(data, filename)[0]


def _parse(data, filename=""):
    """(entries, cut): parse_upload's rows, and whether the sheet held more
    data rows than IMPORT_MAX_ROWS — the ones past it are not read.

    Row numbers are the spreadsheet's own, 1-based including the header, so
    every complaint the preview makes points at a line the operator can see.
    """
    if not data:
        raise BadUpload("the file is empty")
    if len(data) > IMPORT_MAX_BYTES:
        raise BadUpload(f"the file is larger than "
                        f"{IMPORT_MAX_BYTES // (1024 * 1024)} MB")
    name = (filename or "").lower()
    if name.endswith(".xls") and not name.endswith(".xlsx"):
        raise BadUpload("the old .xls format cannot be read — open it in "
                        "Excel and Save As .xlsx")
    # Sniff rather than trust the extension: a .xlsx is a zip, so its first two
    # bytes are PK, and a sheet saved as CSV with the wrong extension is text.
    sheets = (_sheets_from_xlsx(data) if data[:2] == b"PK"
              else _sheets_from_csv(data))
    # First sheet that HAS a header, not first sheet: the template ships a
    # "How to use" page beside the data one, and a copied workbook can carry
    # anything in front of it.
    for _name, grid in sheets:
        found = _header_map(grid)
        if not found:
            continue
        head, cols = found
        # Every row names its own language. There is no file-wide one to fall
        # back on, and a guess from the script would file Marathi under Hindi.
        if "language" not in cols.values():
            raise BadUpload("the sheet has no Language column — add one headed "
                            "“Language” and fill it on every row (Hindi, "
                            "English, Marathi, …)")
        entries = []
        for i, row in enumerate(grid[head + 1:], start=head + 2):
            rec = {"row": i, "wrong": "", "correct": "", "english": "",
                   "language": ""}
            for j, field in cols.items():
                if j < len(row):
                    rec[field] = row[j]
            if rec["wrong"] or rec["correct"] or rec["english"]:
                # A data row past the cap is the proof the sheet was cut: the
                # readers above keep a few rows beyond it for exactly this.
                if len(entries) >= IMPORT_MAX_ROWS:
                    return entries, True
                entries.append(rec)
        return entries, False
    raise BadUpload("no header row found — the first row of the sheet must be "
                    + " / ".join(TEMPLATE_HEADERS))


def _script_fits(word, lang):
    """Could `word` occur in `lang` transcripts at all?

    English is transcribed in Latin letters and every other language in its
    own script, so a Latin row filed under hindi, or a Devanagari one under
    english, can never match anything. The sheet that prompted the upload
    checks was 17,335 Latin rows and 17,335 Devanagari ones filed under one
    language, and half of it would have gone in as pairs that never fire.
    """
    letters = [ch for ch in word if ch.isalpha()]
    if not letters:
        return True
    if lang == languages.ENGLISH:
        return all(ord(ch) <= 0x24F for ch in letters)
    lo, hi = languages.SCRIPT_RANGES.get(lang, (0, 0x10FFFF))
    return any(lo <= ord(ch) <= hi for ch in letters)


def _plan(entries):
    """Decide what each row would do, without touching the database."""
    bank = {(r["language"], r["wrong_word"]): r for r in db.query(
        "SELECT language, wrong_word, correct_word, english_spelling, enabled "
        "FROM word_bank")}
    rows, seen = [], {}
    for e in entries:
        lang = (e["language"] or "").strip().lower()
        rep = {"row": e["row"], "wrong": e["wrong"], "correct": e["correct"],
               "english": e["english"], "language": lang,
               "action": "", "reason": "", "warn": ""}
        rows.append(rep)

        # A pair is scoped to one language, and a blank cell gives it none.
        if not lang:
            rep["action"], rep["reason"] = "skipped", (
                "no Language — fill the cell with one of: "
                + ", ".join(languages.display_name(l) for l in sorted(languages.ALL)))
            continue
        # A language name the system does not know saves a pair that matches
        # no slot and never fires, with no error anywhere to say so.
        if lang not in languages.ALL:
            rep["action"], rep["reason"] = "skipped", (
                f"“{lang}” is not a language this system transcribes — use one "
                f"of: {', '.join(sorted(languages.ALL))}")
            continue
        if not e["wrong"] or not e["correct"]:
            rep["action"], rep["reason"] = "skipped", (
                "needs both a wrong and a correct spelling")
            continue
        if e["wrong"] == e["correct"]:
            rep["action"], rep["reason"] = "skipped", (
                "both spellings are the same, so there is nothing to replace")
            continue
        if len(e["wrong"]) < MIN_WRONG_LEN:
            rep["action"], rep["reason"] = "skipped", (
                "a one-character word cannot be replaced safely")
            continue
        # Parentheses are the marker syntax — the replaced spelling is kept in
        # the text as "correct (wrong)". A pair carrying its own brackets would
        # be re-bracketed on the next sweep and the masking in
        # replace_word_keeping could not tell the two apart.
        if any(c in e["wrong"] or c in e["correct"] for c in "()"):
            rep["action"], rep["reason"] = "skipped", (
                "brackets are reserved — the transcript keeps the replaced "
                "spelling as “correct (wrong)”")
            continue

        key = (lang, e["wrong"])
        if key in seen:
            prev = seen[key]
            prev["action"], prev["reason"] = "skipped", (
                f"the same wrong spelling appears again on row {e['row']}")
        seen[key] = rep

        old = bank.get(key)
        # A blank English cell is "no opinion", not "clear what is there" —
        # _write COALESCEs it away, so calling the row an update would promise
        # a change that does not happen.
        same_english = (not e["english"]
                        or (old or {}).get("english_spelling") == e["english"])
        if not old:
            rep["action"] = "new"
        elif old["correct_word"] == e["correct"] and same_english:
            rep["action"], rep["reason"] = "unchanged", (
                "already in the bank, exactly like this")
        else:
            rep["action"] = "update"
            was = old["correct_word"]
            rep["reason"] = (f"in the bank as → {was}" if was != e["correct"]
                             else "English spelling changed")
        # An operator who disabled a pair did it for a reason — usually a bad
        # correction caught after it had already rewritten transcripts — so an
        # upload mentioning it again must not quietly switch it back on. Said
        # on unchanged rows too: "already there" otherwise reads as "already
        # working", and a disabled pair is not working.
        if old and not old["enabled"]:
            rep["warn"] = ("this pair is switched OFF in the bank and stays "
                           "off — enable it on its row if you want it applied")

    # Chains: A -> B where B -> C also exists. The bank applies its pairs one
    # after another, so both would fire and leave "C (B) (A)" in the segment.
    corrects = {}
    for r in rows:
        if r["action"] in ("new", "update"):
            corrects.setdefault((r["language"], r["wrong"]), r["correct"])
    for (lang, wrong), r in bank.items():
        if r["enabled"]:
            corrects.setdefault((lang, wrong), r["correct_word"])
    for r in rows:
        if r["action"] not in ("new", "update") or r["warn"]:
            continue
        if not _script_fits(r["wrong"], r["language"]):
            r["warn"] = (f"written in a different script from "
                         f"{r['language']} transcripts, so it can never match "
                         "— give this row its own Language")
            continue
        onward = corrects.get((r["language"], r["correct"]))
        if onward and onward != r["correct"]:
            r["warn"] = (f"“{r['correct']}” is itself corrected to "
                         f"“{onward}” — the two would stack")
        elif len(r["wrong"]) < SHORT_WRONG_LEN:
            r["warn"] = ("very short — check it is not a common word before "
                         "applying to past transcripts")
    return rows


# --------------------------------------------------------------------------
# upload checks
# --------------------------------------------------------------------------
#
# The rules in _plan read the sheet; these read the transcripts. A pair is only
# as good as its two spellings, and a sheet can be wrong in ways no rule about
# the sheet itself can see. Measured on a 34,670-row sheet of machine-generated
# company variants (2026-09-12): 1% of its rows matched any transcript, and
# 86.5% of the changes those made were damage — ट्रेन -> ट्रेन्ट rewrote the
# word "train" in 8,469 chunks, and correct Hindi spellings were "corrected"
# into ones that never occur (एक्सिस बैंक -> अक्सिस बैंक, 528 chunks).
#
# So every row that would be written is tried against the transcripts of its
# own language first. One that fails a check is saved switched OFF, with the
# reason in review_note, and waits for a person to read its examples and switch
# it on. On that sheet the checks held back 98% of the damage. A row that
# passes goes in switched on, exactly as before.
#
# The chunk counts come from the FTS index, so they ignore capitals (the index
# lowercases). "Would change" runs the live replace, which does not.

# A one-word wrong spelling in this many chunks is an everyday word (ट्रेन,
# Delivery, Seat), not a garble.
CHECK_COMMON_SEGMENTS = 1000
# A correct spelling in a non-Latin script that the transcripts hold fewer
# times than this is probably not how the name is written (314 of the 353
# Devanagari company names on that sheet appeared zero times). Latin is
# exempt: an English name can be right even if the ASR never once spells it
# right (Cyient, Emami).
CHECK_MIN_CORRECT_SEGMENTS = 5
# A pair that would change this many chunks is read before it runs: on that
# sheet the 20 worst pairs did 99% of the damage.
CHECK_REVIEW_SEGMENTS = 20
# Counting stops here. Past it a spelling is common enough that the exact
# number changes nothing, and fetching every chunk of "की" would not finish.
CHECK_SCAN_CAP = 5000
CHECK_EXAMPLES = 2

# The preview and the confirming upload send the same file twice, and on a big
# sheet the scan is most of a minute, so the second call reuses the first's
# results. Keyed by the file's hash; results are per (language, wrong, correct)
# so a row whose plan changed in between is simply checked again.
_check_cache = {}
_CHECK_CACHE_TTL = 3600
_CHECK_CACHE_MAX = 4

_FTS_IDS_SQL = """
    SELECT p.i::int AS i, s.id
      FROM unnest(%s::text[], %s::text[]) WITH ORDINALITY AS p(w, lang, i)
      CROSS JOIN LATERAL (
          SELECT seg.id FROM segments seg JOIN slots sl ON sl.id = seg.slot_id
           WHERE sl.language = p.lang
             AND seg.tsv @@ phraseto_tsquery('hindi_fts', fts_norm(p.w))
           LIMIT %s) s"""


def _fts_ids(keys):
    """{(spelling, language): [segment id, ...]}, at most CHECK_SCAN_CAP + 1
    ids each — one more than the cap, so "more than the cap" is visible.

    One query per 250 spellings, so a 30,000-row sheet is about 120 round
    trips rather than 30,000. phraseto_tsquery over fts_norm is the expression
    the tsv column is built from, which is what lets the GIN index answer it.
    """
    keys = list(keys)
    out = {}
    for k in range(0, len(keys), 250):
        chunk = keys[k:k + 250]
        got = [[] for _ in chunk]
        for r in db.query(_FTS_IDS_SQL, ([w for w, _l in chunk],
                                         [l for _w, l in chunk],
                                         CHECK_SCAN_CAP + 1)):
            got[r["i"] - 1].append(r["id"])
        out.update(zip(chunk, got))
    return out


def _count(n):
    return f"{CHECK_SCAN_CAP:,}+" if n > CHECK_SCAN_CAP else f"{n:,}"


def _latin(s):
    return not any(ch.isalpha() and ord(ch) > 0x24F for ch in s)


def _check_one(wrong, correct, wrong_ids, n_correct, texts):
    """One row's counts, examples and failed checks (see the section note)."""
    n_wrong, change, examples = len(wrong_ids), 0, []
    for sid in wrong_ids:
        old = texts.get(sid) or ""
        new, n = replace_word_keeping(old, wrong, correct)
        if not n:
            continue
        change += 1
        if len(examples) < CHECK_EXAMPLES:
            at = next((i for i, (a, b) in enumerate(zip(old, new)) if a != b), 0)
            examples.append(old[max(0, at - 50):at + len(wrong) + 50].strip())
    fails = []
    if " " not in wrong and n_wrong >= CHECK_COMMON_SEGMENTS:
        fails.append(("common", f"everyday word — “{wrong}” is in "
                                f"{_count(n_wrong)} transcript chunks"))
    if not _latin(correct) and n_correct < CHECK_MIN_CORRECT_SEGMENTS:
        seen = ("never appears" if not n_correct else
                f"appears in only {n_correct} chunk{'' if n_correct == 1 else 's'}")
        fails.append(("target", f"“{correct}” {seen} in transcripts — check "
                                "it is how this name is written"))
    if n_wrong > n_correct:
        fails.append(("more_common", "the wrong spelling is more common than "
                                     f"the correct one ({_count(n_wrong)} vs "
                                     f"{_count(n_correct)} chunks)"))
    if change >= CHECK_REVIEW_SEGMENTS:
        fails.append(("big", f"would change {_count(change)} chunks — read the "
                             "examples before switching it on"))
    if wrong.lower() == correct.lower():
        fails.append(("caps", "only the capitals differ — search already "
                              "ignores capitals"))
    return {"in_transcripts": n_wrong, "correct_in_transcripts": n_correct,
            "would_change": change, "examples": examples,
            "check_codes": [c for c, _t in fails],
            "checks": [t for _c, t in fails]}


def _check_rows(rows, key=None):
    """Try every row the plan would write against the transcripts.

    Adds in_transcripts, correct_in_transcripts, would_change, examples,
    check_codes, checks and hold to each such row, in place. `key` names the
    upload, so the confirming call reuses what the preview already found.
    """
    todo = [r for r in rows if r["action"] in ("new", "update")]
    if not todo:
        return
    now = time.time()
    for k in [k for k, (t, _v) in list(_check_cache.items())
              if now - t > _CHECK_CACHE_TTL]:
        _check_cache.pop(k, None)
    done = dict(_check_cache[key][1]) if key in _check_cache else {}
    need = [r for r in todo
            if (r["language"], r["wrong"], r["correct"]) not in done]
    if need:
        wrong_ids = _fts_ids({(r["wrong"], r["language"]) for r in need})
        n_correct = {k: len(v) for k, v in
                     _fts_ids({(r["correct"], r["language"]) for r in need}).items()}
        ids = list({i for v in wrong_ids.values() for i in v})
        texts = {}
        for k in range(0, len(ids), 5000):
            for t in db.query("SELECT id, text FROM segments WHERE id = ANY(%s)",
                              (ids[k:k + 5000],)):
                texts[t["id"]] = t["text"] or ""
        for r in need:
            done[(r["language"], r["wrong"], r["correct"])] = _check_one(
                r["wrong"], r["correct"], wrong_ids[(r["wrong"], r["language"])],
                n_correct[(r["correct"], r["language"])], texts)
        if key is not None:
            if key not in _check_cache and len(_check_cache) >= _CHECK_CACHE_MAX:
                _check_cache.pop(min(_check_cache, key=lambda k: _check_cache[k][0]))
            _check_cache[key] = (now, done)
    for r in todo:
        r.update(done[(r["language"], r["wrong"], r["correct"])])
        r["hold"] = bool(r["checks"])


def _write(rows):
    """Insert or update the rows the plan accepted. Returns how many landed."""
    now = db.now_iso()
    todo = [r for r in rows if r["action"] in ("new", "update")]
    if not todo:
        return 0
    con = db.get_con()
    try:
        for r in todo:
            hold = bool(r.get("hold"))
            con.execute(
                """INSERT INTO word_bank (language, wrong_word, correct_word,
                        english_spelling, source, enabled, review_note,
                        created_at, updated_at)
                   VALUES (%s,%s,%s,%s,'upload',%s,%s,%s,%s)
                   ON CONFLICT(language, wrong_word) DO UPDATE SET
                        correct_word = excluded.correct_word,
                        -- Table-qualified on both sides: inside DO UPDATE the
                        -- target row and `excluded` are both in scope and a
                        -- bare column name is ambiguous to Postgres.
                        english_spelling = COALESCE(NULLIF(excluded.english_spelling, ''),
                                                    word_bank.english_spelling),
                        source = COALESCE(word_bank.source, excluded.source),
                        -- An upload never switches a pair ON (see _plan), but
                        -- one that fails the checks switches it OFF: the sheet
                        -- has just made it into something nobody has read.
                        enabled = CASE WHEN excluded.review_note IS NULL
                                       THEN word_bank.enabled ELSE 0 END,
                        review_note = excluded.review_note,
                        updated_at = excluded.updated_at""",
                (r["language"], r["wrong"], r["correct"], r["english"] or None,
                 0 if hold else 1, "; ".join(r["checks"]) if hold else None,
                 now, now))
        con.commit()
    finally:
        con.close()
    invalidate()
    return len(todo)


def import_pairs(data, filename="", dry_run=True):
    """Read a filled-in template and (unless dry_run) add it to the bank.

    Raises BadUpload when the file itself is unreadable or has no Language
    column. Anything wrong with an individual ROW is reported, never raised:
    one mistyped line out of two hundred should cost that line, not the upload.
    """
    entries, cut = _parse(data, filename)
    rows = _plan(entries)
    _check_rows(rows, key=hashlib.sha1(data).hexdigest())
    counts = {"new": 0, "update": 0, "unchanged": 0, "skipped": 0}
    by_check, by_language = {}, {}
    for r in rows:
        counts[r["action"]] = counts.get(r["action"], 0) + 1
        for code in r.get("check_codes", ()):
            by_check[code] = by_check.get(code, 0) + 1
        if r["language"]:
            by_language[r["language"]] = by_language.get(r["language"], 0) + 1
    held = sum(1 for r in rows if r.get("hold"))
    written = 0 if dry_run else _write(rows)
    if not dry_run:
        _log(f"import: {written} pair(s) written from {filename or 'upload'} "
             f"({counts['new']} new, {counts['update']} updated, "
             f"{counts['skipped']} skipped, {held} held for review)")
    return {
        "ok": True,
        "dry_run": bool(dry_run),
        "languages": by_language,
        "filename": filename,
        "counts": {**counts, "rows": len(rows), "held": held,
                   "warnings": sum(1 for r in rows if r["warn"])},
        "checks": by_check,
        "scan_cap": CHECK_SCAN_CAP,
        "truncated_at": IMPORT_MAX_ROWS if cut else 0,
        "written": written,
        "rows": rows,
    }


# --------------------------------------------------------------------------

_HOW_TO_USE = [
    ("Word Bank — how to fill this in", True),
    ("", False),
    ("Put one correction per row on the “Word Bank” sheet. Paste straight in; "
     "the header row must stay as it is.", False),
    ("", False),
    ("Wrong Spelling      the spelling as it appears in the transcript — what the "
     "speech recogniser actually wrote. Required.", False),
    ("Correct Spelling    what it should say. Required.", False),
    ("English Spelling    the word written in English, as it is normally "
     "spelled. Optional; it is shown on the Word Bank page under the pair.", False),
    ("Language            which transcripts the pair corrects — Hindi, English, "
     "Marathi, … Required on every row; pick it from the list in the cell.", False),
    ("", False),
    ("A pair only ever touches transcripts of its own language: a Hindi row never "
     "changes an English channel. One file can mix languages — each row says its "
     "own. A row with no Language is skipped.", False),
    ("", False),
    ("What happens after you upload", True),
    ("", False),
    ("• The file is read and shown back to you first. Nothing is saved until "
     "you confirm it.", False),
    ("• Every row is tried against the transcripts of its language first. A "
     "row that fails a check is saved switched OFF, with the reason, and "
     "changes nothing until someone reads its examples and switches it on. "
     "The checks: the wrong spelling is an everyday word; the correct "
     "spelling never appears in transcripts; the wrong spelling is more "
     "common than the correct one; the pair would change 20 or more chunks; "
     "only the capitals differ.", False),
    ("• A row that passes starts enabled: every transcript recorded from then "
     "on is corrected with it automatically.", False),
    ("• Transcripts ALREADY recorded are not touched. To sweep those, press "
     "“Apply to past” on the pair’s row.", False),
    ("• Uploading a wrong spelling that is already in the bank updates it. A "
     "pair you had disabled stays disabled.", False),
    ("• Rows are skipped if a spelling is missing, if both spellings are the "
     "same, if they contain brackets, or if the Language is missing or not one "
     "this system transcribes (hindi, marathi, english, …).", False),
    ("", False),
    ("The replaced spelling is kept in the transcript in brackets — "
     "महिंद्रा (महेंद्र) — so both spellings can still be searched for.", False),
    ("", False),
    ("Example", True),
]

_EXAMPLES = [
    ("महेंद्र", "महिंद्रा", "Mahindra", "Hindi"),
    ("सेवी", "सेबी", "SEBI", "Hindi"),
    ("निपट", "निफ्टी", "Nifty", "Hindi"),
    ("कॉन्टिडेंटल", "कॉन्टिनेंटल", "Continental", "Hindi"),
    ("Cyent", "Cyient", "Cyient", "English"),
]


def template_bytes():
    """The blank four-column template, as .xlsx bytes.

    Built here rather than kept as a checked-in binary so the headers can never
    drift from _HEADER_ALIASES, and so the instructions sheet is reviewable in
    a diff.
    """
    try:
        from openpyxl import Workbook
        from openpyxl.comments import Comment
        from openpyxl.styles import Alignment, Font, PatternFill
        from openpyxl.worksheet.datavalidation import DataValidation
    except ImportError:
        raise BadUpload("openpyxl is not installed on the server, so the "
                        "template cannot be built. Run: pip install openpyxl")

    head_fill = PatternFill("solid", fgColor="7C5CFF")   # the dashboard accent
    head_font = Font(bold=True, color="FFFFFF", size=11)
    notes = ("The spelling as it appears in the transcript — what the speech "
             "recogniser wrote.",
             "What it should say.",
             "The word written in English. Optional.",
             "Which transcripts the pair corrects — pick from the list. Required.")

    wb = Workbook()
    ws = wb.active
    ws.title = TEMPLATE_SHEET
    ws.freeze_panes = "A2"                # the header stays put while pasting
    for j, (title, note) in enumerate(zip(TEMPLATE_HEADERS, notes), start=1):
        cell = ws.cell(row=1, column=j, value=title)
        cell.fill, cell.font = head_fill, head_font
        cell.alignment = Alignment(vertical="center")
        cell.comment = Comment(note, "Word Bank")
        ws.column_dimensions[cell.column_letter].width = 28
    ws.row_dimensions[1].height = 24
    # The Language cell is a pick-list, so a typo ("Hindl") cannot become a
    # pair filed under a language that matches nothing. Pasted values skip
    # Excel's check; the upload checks every row again anyway.
    order = ["hindi", languages.ENGLISH] + sorted(
        l for l in languages.ALL if l not in ("hindi", languages.ENGLISH))
    pick = DataValidation(
        type="list", formula1='"' + ",".join(map(languages.display_name, order)) + '"',
        allow_blank=True, showErrorMessage=True, errorTitle="Language",
        error="Pick a language from the list.")
    col = ws.cell(row=1, column=TEMPLATE_HEADERS.index("Language") + 1).column_letter
    pick.add(f"{col}2:{col}{IMPORT_MAX_ROWS + 1}")
    ws.add_data_validation(pick)

    doc = wb.create_sheet("How to use")
    doc.column_dimensions["A"].width = 96
    for i, (line, is_head) in enumerate(_HOW_TO_USE, start=1):
        c = doc.cell(row=i, column=1, value=line)
        c.font = Font(bold=True, size=12) if is_head else Font(size=11)
        c.alignment = Alignment(vertical="center")
    at = len(_HOW_TO_USE) + 2
    for j, title in enumerate(TEMPLATE_HEADERS, start=1):
        c = doc.cell(row=at, column=j, value=title)
        c.fill, c.font = head_fill, head_font
        if j > 1:
            doc.column_dimensions[c.column_letter].width = 24
    for i, ex in enumerate(_EXAMPLES, start=at + 1):
        for j, val in enumerate(ex, start=1):
            doc.cell(row=i, column=j, value=val)

    buf = io.BytesIO()
    wb.save(buf)
    return buf.getvalue()


if __name__ == "__main__":
    import sys
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "backfill":
        backfill_markers()
    elif cmd == "template":
        out = sys.argv[2] if len(sys.argv) > 2 else TEMPLATE_FILENAME
        with open(out, "wb") as fh:
            fh.write(template_bytes())
        print(f"wrote {out}")
    elif cmd == "import" and len(sys.argv) > 2:
        path = sys.argv[2]
        with open(path, "rb") as fh:
            rep = import_pairs(fh.read(), path, dry_run="--apply" not in sys.argv)
        c = rep["counts"]
        print(f"{c['rows']} row(s): {c['new']} new, {c['update']} update, "
              f"{c['unchanged']} unchanged, {c['skipped']} skipped, "
              f"{c['warnings']} warning(s)"
              + ("   [dry run — add --apply to write]" if rep["dry_run"] else ""))
        for r in rep["rows"]:
            if r["action"] == "skipped" or r["warn"]:
                print(f"  row {r['row']:>4}  {r['action']:<9} {r['wrong']} -> "
                      f"{r['correct']}   {r['reason'] or r['warn']}")
    else:
        print("usage: python wordbank.py backfill\n"
              "       python wordbank.py template [out.xlsx]\n"
              "       python wordbank.py import <file.xlsx> [--apply]")
