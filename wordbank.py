"""The word bank: approved wrong->right spellings, replayed for free.

Pairs are added on the Word Bank page, by hand or from an Excel upload. Since
2026-09-22 no pair rewrites a transcript unless somebody asks it to, with
"Apply to past" on its row or "Apply all to past" over the bank. The three
paths that used to run unattended — ingest (apply_to_segments), saving an
upload, and switching a pair on (retro_apply) — are each behind a switch that
defaults to off; see "the automatic-apply switches" below.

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

Kept separate from dashboard.py so ingest.py can import it without pulling in
anything dashboard-shaped.
"""
import codecs
import csv
import heapq
import io
import itertools
import os
import tempfile
import threading
import time
import traceback
import uuid

from psycopg2 import sql as pg_sql
from psycopg2.extras import execute_values

import db
import languages
import matcher

_lock = threading.Lock()
_pairs = None    # {language: _Index over [(wrong, correct, bank_id, etype)]}
_stamp = None    # staleness key of the word_bank table

_retro_running = set()
_retro_lock = threading.Lock()
_sweep_lock = threading.Lock()   # one archive sweep writes at a time (retro_apply)


# --------------------------------------------------------------------------
# the automatic-apply switches
# --------------------------------------------------------------------------
# Three paths used to rewrite transcripts with nobody reading the result:
# every freshly transcribed slot (apply_to_segments, called by ingest), every
# pair an upload switched on (start_bulk_retro, called by _run_save), and
# every pair switched on by hand (retro_apply, from the PATCH endpoint).
#
# All three are OFF. The bank still collects pairs, still checks an upload row
# by row, still counts what each pair WOULD change — it just does not write
# until a person presses a button. What that buys is the thing the sweeps kept
# costing: one pair rewrote 395,847 segments before anyone read it, and a sheet
# of generated spellings measured 86.5% harm with 1% of its rows matching
# anything (2026-09-12). A button can be pressed on 20 chunks first; a sweep
# that starts by itself cannot.
#
# Set one to 1 to put that path back. Read once at import, so the stack has to
# be restarted for a change to take.
AUTO_INGEST = os.environ.get("WORDBANK_AUTO_INGEST", "0") == "1"
AUTO_UPLOAD_SWEEP = os.environ.get("WORDBANK_AUTO_UPLOAD_SWEEP", "0") == "1"
AUTO_ENABLE_SWEEP = os.environ.get("WORDBANK_AUTO_ENABLE_SWEEP", "0") == "1"


def auto_flags():
    """What the page tells the operator about these three, in one place."""
    return {"ingest": AUTO_INGEST, "upload_sweep": AUTO_UPLOAD_SWEEP,
            "enable_sweep": AUTO_ENABLE_SWEEP}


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


def _word_spans(text):
    """[(start, end)] of the words in text — maximal runs of the characters
    replace_word counts as part of a word (matcher._is_word_char: letters and
    combining marks, so matras and the virama never split a word)."""
    spans, i, n, isw = [], 0, len(text), matcher._is_word_char
    while i < n:
        if isw(text[i]):
            j = i + 1
            while j < n and isw(text[j]):
                j += 1
            spans.append((i, j))
            i = j
        else:
            i += 1
    return spans


class _Index:
    """One language's enabled pairs, found by looking a chunk's own words up.

    The replay used to ask every pair "is your wrong spelling in this chunk?"
    — cheap at a few hundred pairs, 45 s a recording at a million (measured
    2026-09-17). This reads the chunk once instead: at each word it looks up
    the phrase of 1, 2 … maxw words starting there, as the exact text between
    the first word's start and the last one's end, spaces and punctuation
    included. So "राहुल-गांधी" is not a hit for a "राहुल गांधी" pair, exactly as
    `in` did not make it one, and the cost follows the chunk's length rather
    than the size of the bank.

    A wrong spelling that starts or ends with something that is not a letter
    ("Gnim,", "COVID 19") has no word boundary to be found at, so those few
    are still tested with `in`.

    What a hit then does is unchanged — replace_word_keeping, in the same
    longest-first order. Against the old loop over 318,473 real chunks, every
    one came out byte-identical (2026-09-17).
    """

    def __init__(self, pairs):
        # Longest wrong form first, as before: a specific pair wins over a
        # shorter overlapping one. Positions in this list ARE that order.
        self.pairs = sorted(pairs, key=lambda p: -len(p[0]))
        self.exact, self.loose, self.maxw = {}, [], 1
        isw = matcher._is_word_char
        for pos, (wrong, *_rest) in enumerate(self.pairs):
            if wrong and isw(wrong[0]) and isw(wrong[-1]):
                self.exact.setdefault(wrong, pos)
                self.maxw = max(self.maxw, len(_word_spans(wrong)))
            elif wrong:
                self.loose.append(pos)

    def __len__(self):
        return len(self.pairs)

    def candidates(self, text):
        """Positions of the pairs whose wrong spelling occurs in text as a
        run of whole words — a superset of the ones that will replace."""
        if not text:
            return set()
        spans, found, exact, maxw = _word_spans(text), set(), self.exact, self.maxw
        for i in range(len(spans)):
            start = spans[i][0]
            for j in range(i, min(i + maxw, len(spans))):
                pos = exact.get(text[start:spans[j][1]])
                if pos is not None:
                    found.add(pos)
        for pos in self.loose:
            if self.pairs[pos][0] in text:
                found.add(pos)
        return found

    def walk(self, text, replace):
        """Offer each pair that occurs in text to replace(pair), in bank order.

        replace returns the chunk's new text, or None when it changed nothing.
        One pass, as the old loop was: a pair only ever sees the text the pairs
        before it left. A replacement can write a later pair's wrong spelling
        (a chain), so the new text is looked up again for pairs still to come.
        """
        heap = sorted(self.candidates(text))
        seen = set(heap)
        while heap:
            pos = heapq.heappop(heap)
            new = replace(self.pairs[pos])
            if new is None:
                continue
            for q in self.candidates(new):
                if q > pos and q not in seen:
                    seen.add(q)
                    heapq.heappush(heap, q)


def _load_indexes():
    """{language: _Index} of every enabled pair.

    Read through a server-side cursor as plain tuples: a million rows as dicts
    would be a gigabyte on the way in, and this runs in the ingest process.
    """
    by = {}
    con = db.get_con()
    try:
        cur = con.raw.cursor(name="wordbank_pairs")
        cur.itersize = 50000
        cur.execute("SELECT language, wrong_word, correct_word, id, entity_type "
                    "FROM word_bank WHERE enabled=1")
        for lang, wrong, correct, bid, etype in cur:
            by.setdefault(lang, []).append((wrong, correct, bid, etype))
        cur.close()
    finally:
        con.close()
    return {lang: _Index(pairs) for lang, pairs in by.items()}


def index_for(language):
    """The _Index of one language's enabled pairs (empty when it has none)."""
    global _pairs, _stamp
    stamp = _current_stamp()
    with _lock:
        if _pairs is None or _stamp != stamp:
            _pairs, _stamp = _load_indexes(), stamp
        return _pairs.get(language) or _Index([])


def pairs_for(language):
    """[(wrong, correct, bank_id, entity_type)] for one language, longest
    wrong form first so a specific pair wins over a shorter overlapping one."""
    return index_for(language).pairs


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
    the normal case until an operator approves something. Pairs are found by
    looking each chunk's words up (_Index), so a bank of a million costs about
    what one of a thousand does.

    Does nothing at all unless WORDBANK_AUTO_INGEST=1 (see the switches at the
    head of this file). A new transcript is stored as the ASR emitted it, and
    the bank is replayed over it only when somebody presses Apply to past.
    """
    if not AUTO_INGEST:
        return 0
    index = index_for(language)
    if not len(index) or not inserted:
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
            state = {"text": seg["text"] or "", "corrected": seg["corrected_text"]}

            def replace(pair, seg=seg, state=state):
                nonlocal total
                wrong, correct, bank_id, etype = pair
                text = state["text"]
                new_text, n = replace_in_segment(con, seg["id"], text,
                                                 state["corrected"], wrong, correct)
                if not n:
                    return None
                record_finding(con, seg, wrong, correct, "auto",
                               entity_type=etype, original_text=text)
                state["text"], state["corrected"] = new_text, None
                total += n
                hit_ids[bank_id] = hit_ids.get(bank_id, 0) + n
                return new_text

            index.walk(state["text"], replace)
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


_CANDIDATE_COLS = """seg.id, seg.slot_id, sl.channel_slug, sl.language,
    to_char((sl.air_time)::timestamp + make_interval(secs => trunc((seg.start_sec)::numeric)::int), 'YYYY-MM-DD HH24:MI:SS') AS air_time
    FROM segments seg JOIN slots sl ON sl.id = seg.slot_id"""


def _candidates(language, wrong):
    """Segments of `language` that may hold `wrong` — a superset; the real
    filter is replace_in_segment's whole-word rule.

    Found through the FTS index, not a LIKE scan. The scan was subsecond at
    110k segments and is 18 s per Hindi pair at 5.1M (2,389 pairs took 4.5
    hours on 2026-09-14); the index answers the same pair in milliseconds.
    Measured against all 491,710 rewrites the bank had made by 2026-09-17, the
    index found every one but "AIDMK2" — a word the whole-word rule should not
    have split either. The index ignores capitals and accents, which only
    widens the net. A wrong form with no indexable token (punctuation only)
    falls back to the scan.
    """
    q = db.query("SELECT numnode(phraseto_tsquery('hindi_fts', fts_norm(%s))) AS n",
                 (wrong,), one=True)
    if q and q["n"]:
        return db.query(
            f"""SELECT {_CANDIDATE_COLS}
                 WHERE sl.language = %s
                   AND seg.tsv @@ phraseto_tsquery('hindi_fts', fts_norm(%s))""",
            (language, wrong))
    return db.query(f"SELECT {_CANDIDATE_COLS} "
                    "WHERE sl.language = %s AND seg.text ILIKE %s",
                    (language, f"%{wrong}%"))


def retro_apply(bank_id):
    """Apply one approved pair to the whole archive. Runs in a background
    thread (dashboard.py's retro_match pattern).

    Started by hand, always: the Apply to past button on a pair's row, or
    Apply all to past over the bank. The LLM flags a spelling in one sentence,
    and the same string can be a legitimate word elsewhere in the archive, so
    nothing decides on its own that the archive should be rewritten — not an
    upload, not switching a pair on (WORDBANK_AUTO_UPLOAD_SWEEP and
    WORDBANK_AUTO_ENABLE_SWEEP put those back). Every rewrite writes an audit
    finding carrying the original segment text, so a sweep is reversible.

    Sweeps take turns (_sweep_lock). replace_in_segment writes what it read
    without re-checking, so two sweeps rewriting one segment at once would
    lose one of the two corrections — and Apply all runs a queue of them.
    """
    with _retro_lock:
        if bank_id in _retro_running:
            return 0
        _retro_running.add(bank_id)
    try:
        with _sweep_lock:
            bank = db.query("SELECT * FROM word_bank WHERE id=%s", (bank_id,), one=True)
            if not bank:
                return 0
            wrong, correct = bank["wrong_word"], bank["correct_word"]
            cands = _candidates(bank["language"], wrong)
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
                    # Not updated_at: a sweep is not an edit of the pair, and
                    # updated_at is part of the stamp that rebuilds every
                    # language's lookup index for ingest (index_for).
                    con.execute("UPDATE word_bank SET retro_applied_count = "
                                "retro_applied_count + %s WHERE id=%s",
                                (total, bank_id))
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
    """Put back every transcript this pair rewrote (see _undo_pair).

    Takes its turn with the sweeps (_sweep_lock, see retro_apply): an undo
    reads a segment and writes it back, and a sweep that now starts on its own
    rewriting the same segment in between would have its correction lost.
    """
    with _sweep_lock:
        return _undo_pair(bank_id, disable, since, sources)


def _undo_pair(bank_id, disable=True, since=None, sources=None):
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
# Sequential, not parallel: running pairs at once would have several threads
# rewriting the same segment from different directions. Sequential also means
# the progress readout is honest and cancel lands between pairs rather than in
# the middle of one.
#
# The same run serves an upload: import_pairs hands it the pairs the sheet
# switched on (origin "upload"), so saving a sheet applies it to the past with
# nobody pressing anything, and "Undo this sweep" takes the whole upload back.
# A second upload saved while a run is going joins that run rather than
# waiting for someone to notice it did not happen.

_bulk_lock = threading.Lock()
# One dict for both directions. `undoing` says which way the run in progress is
# going; the sweep's own totals are kept separate from the undo's so the
# summary still reads "1,204 chunks changed" after they have been put back.
_bulk = {"running": False, "undoing": False, "cancel": False, "total": 0,
         "done": 0, "current": None, "replacements": 0, "segments": 0,
         "errors": [], "started_at": None, "finished_at": None, "swept": [],
         "undone_at": None, "undone_segments": 0, "origin": None, "label": None}
_bulk_ids = []       # the run's work list; _bulk_pos indexes into it, uploads append
_bulk_pos = 0        # how far down _bulk_ids the run has taken work from
_bulk_waiting = []   # pairs switched on while an undo ran — swept once it ends


def bulk_state():
    with _bulk_lock:
        return dict(_bulk, errors=list(_bulk["errors"]), swept=list(_bulk["swept"]))


# Which pairs' wrong spellings occur ANYWHERE in their language, 500 a query.
# An upload of a million generated spellings is mostly spellings no broadcast
# ever produced (99% of a 34k sheet, 2026-09-12); each of those would otherwise
# cost a full retro_apply — two queries, three connections, a stamp — to learn
# there is nothing to change.
#
# The chunk search sits in an OFFSET 0 subquery on purpose. Written as a plain
# EXISTS (or LATERAL … LIMIT 1) the planner expects an early hit and walks every
# slot of the language testing chunks one by one — a spelling that occurs
# nowhere then reads all 3M Hindi chunks, and a batch of 500 ran past five
# minutes. Fenced off, the FTS index answers first: 2,387 pairs in 5 s.
_SWEEP_BATCH = 500
_OCCURS_SQL = """
    SELECT p.i::int AS i
      FROM unnest(%s::text[], %s::text[]) WITH ORDINALITY AS p(w, lang, i)
     WHERE numnode(phraseto_tsquery('hindi_fts', fts_norm(p.w))) = 0
        OR EXISTS (
             SELECT 1
               FROM (SELECT seg.slot_id FROM segments seg
                      WHERE seg.tsv @@ phraseto_tsquery('hindi_fts', fts_norm(p.w))
                     OFFSET 0) m
               JOIN slots sl ON sl.id = m.slot_id AND sl.language = p.lang)"""


def _split_by_occurrence(ids):
    """(pairs to sweep as [(id, wrong, correct)], ids with nothing to find).

    A wrong spelling with no indexable word counts as occurring: retro_apply
    falls back to a scan for those, and this cannot vouch for them.
    """
    rows = db.query("SELECT id, language, wrong_word, correct_word FROM word_bank "
                    "WHERE id = ANY(%s)", (list(ids),))
    by_id = {r["id"]: r for r in rows}
    rows = [by_id[i] for i in ids if i in by_id]      # keep the run's order
    if not rows:
        return [], []
    hit = {r["i"] - 1 for r in db.query(
        _OCCURS_SQL, ([r["wrong_word"] for r in rows], [r["language"] for r in rows]))}
    sweep = [(r["id"], r["wrong_word"], r["correct_word"])
             for k, r in enumerate(rows) if k in hit]
    absent = [r["id"] for k, r in enumerate(rows) if k not in hit]
    return sweep, absent


def _end_run_locked(**fields):
    """Mark the run over; returns the pairs switched on while it could not
    take them, for the caller to start once it has let go of _bulk_lock."""
    _bulk.update(running=False, current=None, **fields)
    waiting = list(_bulk_waiting)
    _bulk_waiting.clear()
    return waiting


def _bulk_worker():
    global _bulk_pos
    waiting = []
    try:
        while True:
            with _bulk_lock:
                # Decided under the lock start_bulk_retro appends under, so a
                # pair saved at the last moment is either still read by this
                # run or waits for the next — never left on a list nobody reads.
                if _bulk["cancel"] or _bulk_pos >= len(_bulk_ids):
                    waiting = _end_run_locked(finished_at=db.now_iso())
                    break
                batch = _bulk_ids[_bulk_pos:_bulk_pos + _SWEEP_BATCH]
                _bulk_pos += len(batch)
                _bulk["current"] = {"id": None, "checking": len(batch)}
            sweep, absent = _split_by_occurrence(batch)
            if absent:
                # Swept, and nothing to change: stamped as retro_apply would
                # have stamped it, so the row says "Nothing to change".
                db.execute("""UPDATE word_bank SET retro_last_at=%s, retro_last_count=0,
                                     retro_last_segments=0, retro_last_error=NULL
                               WHERE id = ANY(%s)""", (db.now_iso(), absent))
            with _bulk_lock:
                # Pairs deleted since they were queued are in neither list.
                _bulk["done"] += len(batch) - len(sweep)
            for bid, wrong, correct in sweep:
                with _bulk_lock:
                    if _bulk["cancel"]:
                        break
                    _bulk["current"] = {"id": bid, "wrong": wrong, "correct": correct}
                n = retro_apply(bid)
                after = db.query("""SELECT retro_last_segments, retro_last_error
                                      FROM word_bank WHERE id=%s""", (bid,), one=True) or {}
                segs = after.get("retro_last_segments") or 0
                with _bulk_lock:
                    _bulk["done"] += 1
                    _bulk["replacements"] += n or 0
                    _bulk["segments"] += segs
                    if after.get("retro_last_error"):
                        _bulk["errors"].append({"id": bid, "wrong": wrong,
                                                "error": after["retro_last_error"]})
                    elif segs:
                        _bulk["swept"].append({"id": bid, "wrong": wrong,
                                               "correct": correct, "segments": segs})
    except Exception:
        _log("bulk sweep error:\n" + traceback.format_exc())
        with _bulk_lock:
            _bulk["errors"].append({"id": None, "wrong": "",
                                    "error": "the sweep stopped early"})
            waiting = _end_run_locked(finished_at=db.now_iso())
    if waiting:
        start_bulk_retro(waiting, origin="upload")


def start_bulk_retro(ids=None, origin="all", label=None):
    """Sweep pairs through the archive in the background. (count, error).

    ids=None is every enabled pair — the Apply all button, which refuses to
    start over a run already going. A list is the pairs an upload has just
    switched on: it joins a running sweep, or waits for a running undo (or a
    sweep somebody has just stopped) to end and then starts its own. count is
    how many were added.
    """
    global _bulk_pos
    if ids is None:
        ids = [r["id"] for r in db.query(
            "SELECT id FROM word_bank WHERE enabled=1 ORDER BY id")]
        if not ids:
            return 0, "there are no enabled pairs to apply"
        joinable = False
    else:
        ids = list(dict.fromkeys(int(i) for i in ids))
        if not ids:
            return 0, None
        joinable = True
    with _bulk_lock:
        if _bulk["running"]:
            if not joinable:
                return 0, "a sweep is already running"
            # Only against what is still ahead: a pair swept a minute ago that
            # the new sheet has just changed is swept again.
            wait = _bulk["undoing"] or _bulk["cancel"]
            ahead = (set(_bulk_waiting) if wait
                     else set(_bulk_ids[_bulk_pos:]))
            new = [i for i in ids if i not in ahead]
            if wait:
                _bulk_waiting.extend(new)
            else:
                _bulk_ids.extend(new)
                _bulk["total"] = len(_bulk_ids)
            return len(new), None
        _bulk_ids[:] = ids
        _bulk_pos = 0
        _bulk.update(running=True, undoing=False, cancel=False, total=len(ids),
                     done=0, current=None, replacements=0, segments=0,
                     errors=[], started_at=db.now_iso(), finished_at=None,
                     swept=[], undone_at=None, undone_segments=0,
                     origin=origin, label=label)
    threading.Thread(target=_bulk_worker, daemon=True).start()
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
            waiting = _end_run_locked(undoing=False, undone_at=db.now_iso())
        if waiting:
            start_bulk_retro(waiting, origin="upload")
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
    reaches every correction that writes one. Idempotent: a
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
# A list of known ASR manglings is prepared away from the dashboard and
# uploaded here in one go.
#
# So: a fixed three-column sheet, the columns the operator asked for and no
# others. Wrong Spelling, Correct Spelling, English Spelling. Everything else a
# word_bank row needs is either supplied once for the whole file (language) or
# defaulted (enabled, entity_type), because a column that must be filled in
# identically on every line is a column that gets filled in wrong.
#
# The import is a two-step: the file is READ and checked (a job the page
# follows — see "jobs" below), and nothing is written to the bank until the
# operator has seen what the check found and pressed save. That is not ceremony. An enabled pair rewrites every transcript that
# arrives afterwards, unattended, and this project has already had one pair
# rewrite 395,847 segments before anyone noticed — a preview is the cheapest
# place to catch that, and the only one that costs nothing to ignore.

TEMPLATE_FILENAME = "word-bank-template.xlsx"
TEMPLATE_SHEET = "Word Bank"
TEMPLATE_HEADERS = ("Wrong Spelling", "Correct Spelling", "English Spelling",
                    "Language")

# As many rows as one Excel sheet can hold: 1,048,576, less the header row.
# Raised from 5,000 (2026-09-12, a 34,670-row sheet) and from 50,000
# (2026-09-17, sheets of millions of rows asked for). A CSV can be longer; the
# preview says so when it has to cut a file short.
#
# Nothing below holds the sheet in memory to reach this. The file is streamed
# from disk into word_bank_import_rows, planned there in SQL, checked a few
# thousand rows at a time, and saved in blocks — measured on a 1,048,575-row
# sheet before the change, merely reading and planning it in memory took
# 1.5 GB of the dashboard process, which is also the transcription pipeline.
IMPORT_MAX_ROWS = 1_048_575
# A full sheet of the generated-variant kind is 44 MB as .xlsx; the same rows
# as CSV are several times that.
IMPORT_MAX_BYTES = 200 * 1024 * 1024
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


def _iter_sheets(path):
    """Yield (title, rows) per sheet, rows an iterator of cleaned cell lists.

    Streaming: read-only openpyxl, and csv over the open file, so a sheet of a
    million rows is never held — the caller takes what it needs row by row.
    """
    with open(path, "rb") as fh:
        magic = fh.read(2)
    # Sniff rather than trust the extension: a .xlsx is a zip, so its first two
    # bytes are PK, and a sheet saved as CSV with the wrong extension is text.
    if magic != b"PK":
        yield "CSV", _csv_rows(path)
        return
    try:
        import openpyxl
    except ImportError:
        raise BadUpload("openpyxl is not installed on the server, so .xlsx "
                        "files cannot be read. Save the sheet as CSV, or run "
                        "pip install openpyxl.")
    try:
        wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
    except Exception as exc:
        raise BadUpload(f"not a readable .xlsx file ({type(exc).__name__})")
    try:
        for ws in wb.worksheets:
            yield ws.title, ([_clean(c) for c in row[:_MAX_COLS]]
                             for row in ws.iter_rows(values_only=True))
    finally:
        wb.close()


def _csv_encoding(path):
    """utf-16 when it says so, utf-8 when every byte of it decodes, else cp1252.

    Decided over the whole file before any row is read — a failure on row
    900,000 cannot be taken back once the rows before it are staged.
    """
    with open(path, "rb") as fh:
        if fh.read(2) in (b"\xff\xfe", b"\xfe\xff"):
            return "utf-16"
    dec = codecs.getincrementaldecoder("utf-8")()
    try:
        with open(path, "rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 20), b""):
                dec.decode(chunk)
        dec.decode(b"", final=True)
        return "utf-8-sig"
    except UnicodeDecodeError:
        return "cp1252"


def _csv_rows(path):
    with open(path, encoding=_csv_encoding(path), newline="",
              errors="replace") as fh:
        sample = fh.read(4096)
        fh.seek(0)
        try:
            dialect = csv.Sniffer().sniff(sample, delimiters=",;\t|")
        except csv.Error:
            dialect = csv.excel
        for row in csv.reader(fh, dialect):
            yield [_clean(c) for c in row[:_MAX_COLS]]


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
    """[{row, wrong, correct, english, language}] from an .xlsx or .csv upload.

    For small callers holding the file as bytes; the import itself streams.
    """
    path = _spool(data, filename)
    try:
        return list(_entries(path, filename, {}))
    finally:
        _unlink(path)


def _spool(data, filename=""):
    """Write upload bytes to a private temp file; returns its path."""
    fd, path = tempfile.mkstemp(prefix="wordbank-import-",
                                suffix=os.path.splitext(filename or "")[1][:8])
    with os.fdopen(fd, "wb") as fh:
        fh.write(data)
    return path


def _unlink(path):
    try:
        if path:
            os.unlink(path)
    except OSError:
        pass


def _entries(path, filename, state):
    """Yield the sheet's rows as {row, wrong, correct, english, language}.

    Sets state["cut"] when the sheet held more data rows than IMPORT_MAX_ROWS
    — the ones past it are not read. Row numbers are the spreadsheet's own,
    1-based including the header, so every complaint the preview makes points
    at a line the operator can see.
    """
    size = os.path.getsize(path)
    if not size:
        raise BadUpload("the file is empty")
    if size > IMPORT_MAX_BYTES:
        raise BadUpload(f"the file is larger than "
                        f"{IMPORT_MAX_BYTES // (1024 * 1024)} MB")
    name = (filename or "").lower()
    if name.endswith(".xls") and not name.endswith(".xlsx"):
        raise BadUpload("the old .xls format cannot be read — open it in "
                        "Excel and Save As .xlsx")
    sheets = _iter_sheets(path)
    try:
        # First sheet that HAS a header, not first sheet: the template ships a
        # "How to use" page beside the data one, and a copied workbook can
        # carry anything in front of it.
        for _title, rows in sheets:
            head = list(itertools.islice(rows, _HEADER_SCAN_ROWS))
            found = _header_map(head)
            if not found:
                continue
            at, cols = found
            # Every row names its own language. There is no file-wide one to
            # fall back on, and a guess from the script would file Marathi
            # under Hindi.
            if "language" not in cols.values():
                raise BadUpload("the sheet has no Language column — add one "
                                "headed “Language” and fill it on every row "
                                "(Hindi, English, Marathi, …)")
            n = 0
            for i, row in enumerate(itertools.chain(head[at + 1:], rows),
                                    start=at + 2):
                rec = {"row": i, "wrong": "", "correct": "", "english": "",
                       "language": ""}
                for j, field in cols.items():
                    if j < len(row):
                        rec[field] = row[j]
                if rec["wrong"] or rec["correct"] or rec["english"]:
                    # A data row past the cap is the proof the sheet was cut.
                    if n >= IMPORT_MAX_ROWS:
                        state["cut"] = True
                        return
                    n += 1
                    yield rec
            return
    finally:
        sheets.close()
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


_LANGUAGE_LIST = None


def _row_skip(e, lang):
    """Why this row can never become a pair, judged from the row alone; ''
    when it can. The rules that need the rest of the sheet or the bank (a
    repeated spelling, what the bank already says) run in SQL: _plan_staged."""
    global _LANGUAGE_LIST
    if not lang:
        if _LANGUAGE_LIST is None:
            _LANGUAGE_LIST = ", ".join(languages.display_name(l)
                                       for l in sorted(languages.ALL))
        return "no Language — fill the cell with one of: " + _LANGUAGE_LIST
    # A language name the system does not know saves a pair that matches no
    # slot and never fires, with no error anywhere to say so.
    if lang not in languages.ALL:
        return (f"“{lang}” is not a language this system transcribes — use one "
                f"of: {', '.join(sorted(languages.ALL))}")
    if not e["wrong"] or not e["correct"]:
        return "needs both a wrong and a correct spelling"
    if e["wrong"] == e["correct"]:
        return "both spellings are the same, so there is nothing to replace"
    if len(e["wrong"]) < MIN_WRONG_LEN:
        return "a one-character word cannot be replaced safely"
    # Parentheses are the marker syntax — the replaced spelling is kept in the
    # text as "correct (wrong)". A pair carrying its own brackets would be
    # re-bracketed on the next sweep and the masking in replace_word_keeping
    # could not tell the two apart.
    if any(c in e["wrong"] or c in e["correct"] for c in "()"):
        return ("brackets are reserved — the transcript keeps the replaced "
                "spelling as “correct (wrong)”")
    return ""


_STAGE_BATCH = 5000
_STAGE_SQL = """INSERT INTO word_bank_import_rows
                  (job_id, row_no, wrong, correct, english, language, action,
                   reason, script_ok) VALUES %s"""


def _stage(con, job, entries):
    """Stream the sheet's rows into word_bank_import_rows. Returns row count."""
    cur, batch, n = con.raw.cursor(), [], 0
    for e in entries:
        lang = (e["language"] or "").strip().lower()
        why = _row_skip(e, lang)
        batch.append((job["id"], e["row"], e["wrong"], e["correct"], e["english"],
                      lang, "skipped" if why else "new", why,
                      0 if (not why and not _script_fits(e["wrong"], lang)) else 1))
        if len(batch) >= _STAGE_BATCH:
            execute_values(cur, _STAGE_SQL, batch, page_size=_STAGE_BATCH)
            con.commit()
            n += len(batch)
            batch = []
            job["read"] = n
    if batch:
        execute_values(cur, _STAGE_SQL, batch, page_size=_STAGE_BATCH)
        con.commit()
        n += len(batch)
    job["read"] = n
    return n


# The rest of the plan, as statements over the staged sheet — the same rules
# the in-memory planner applied, without a dict of the sheet or of the bank.
# Every row is staged as 'new'; these touch only the rows that turn out not to
# be. An UPDATE writes a new version of every row it matches even when nothing
# changes, and on a sheet of a million rows two passes that each rewrote all of
# them took six minutes where the in-memory planner took eight seconds.
_PLAN_SQL = [
    # The same wrong spelling twice: every copy but the last is skipped,
    # pointing at the next one. The repeated spellings are found by hashing
    # first and only their rows are ordered: a window over the whole sheet
    # sorted a million Devanagari strings in locale order, on disk, for 47 s.
    """UPDATE word_bank_import_rows r
          SET action = 'skipped',
              reason = 'the same wrong spelling appears again on row ' || d.nxt
         FROM (SELECT s.row_no, lead(s.row_no) OVER (PARTITION BY s.language, s.wrong
                                                     ORDER BY s.row_no) AS nxt
                 FROM word_bank_import_rows s
                 JOIN (SELECT language, wrong FROM word_bank_import_rows
                        WHERE job_id = %(job)s AND action = 'new'
                        GROUP BY language, wrong HAVING COUNT(*) > 1) twice
                   ON twice.language = s.language AND twice.wrong = s.wrong
                WHERE s.job_id = %(job)s AND s.action = 'new') d
        WHERE r.job_id = %(job)s AND r.row_no = d.row_no AND d.nxt IS NOT NULL""",
    # Already in the bank. A blank English cell is "no opinion", not "clear
    # what is there" — the save COALESCEs it away, so calling the row an
    # update would promise a change that does not happen. An operator who
    # disabled a pair did it for a reason, so an upload mentioning it again
    # does not switch it back on, and says so on unchanged rows too.
    """UPDATE word_bank_import_rows r
          SET was_enabled = b.enabled,
              action = CASE WHEN b.correct_word = r.correct
                             AND (r.english = '' OR b.english_spelling = r.english)
                            THEN 'unchanged' ELSE 'update' END,
              reason = CASE WHEN b.correct_word = r.correct
                             AND (r.english = '' OR b.english_spelling = r.english)
                            THEN 'already in the bank, exactly like this'
                            WHEN b.correct_word <> r.correct
                            THEN 'in the bank as → ' || b.correct_word
                            ELSE 'English spelling changed' END,
              warn = CASE WHEN b.enabled = 0 THEN %(warn_off)s ELSE '' END
         FROM word_bank b
        WHERE r.job_id = %(job)s AND r.action = 'new'
          AND b.language = r.language AND b.wrong_word = r.wrong""",
    # Script, then chains (A -> B where B -> C also exists — the bank applies
    # pairs one after another, so both would fire and leave "C (B) (A)"; the
    # sheet's own pair wins over the bank's), then very short spellings.
    """UPDATE word_bank_import_rows r
          SET warn = w.warn
         FROM (SELECT r2.row_no,
                      CASE
                        WHEN r2.script_ok = 0
                        THEN 'written in a different script from ' || r2.language
                             || ' transcripts, so it can never match — give this row its own Language'
                        WHEN COALESCE(u.correct, b.correct_word) <> r2.correct
                        THEN '“' || r2.correct || '” is itself corrected to “'
                             || COALESCE(u.correct, b.correct_word) || '” — the two would stack'
                        WHEN length(r2.wrong) < %(short_len)s THEN %(warn_short)s
                        ELSE '' END AS warn
                 FROM word_bank_import_rows r2
                 LEFT JOIN word_bank_import_rows u
                        ON u.job_id = r2.job_id AND u.action IN ('new', 'update')
                       AND u.language = r2.language AND u.wrong = r2.correct
                 LEFT JOIN word_bank b
                        ON b.enabled = 1 AND b.language = r2.language
                       AND b.wrong_word = r2.correct
                WHERE r2.job_id = %(job)s AND r2.action IN ('new', 'update')
                  AND r2.warn = '') w
        WHERE r.job_id = %(job)s AND r.row_no = w.row_no AND w.warn <> ''""",
]


def _plan_staged(con, job):
    params = {"job": job["id"], "short_len": SHORT_WRONG_LEN,
              "warn_off": ("this pair is switched OFF in the bank and stays "
                           "off — enable it on its row if you want it applied"),
              "warn_short": ("very short — check it is not a common word "
                             "before applying to past transcripts")}
    # Statistics first: the table was empty a minute ago, and without them the
    # planner joins a million rows one index probe at a time (105 s -> 3 s).
    con.execute("ANALYZE word_bank_import_rows")
    con.execute("SET LOCAL work_mem = '128MB'")
    for sql in _PLAN_SQL:
        con.execute(sql, params)
    con.commit()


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


# Rows checked per round: two FTS lookups per distinct spelling, then the
# chunks they found. The chunk texts are fetched and dropped per sub-batch of
# at most _CHECK_TEXTS ids, so a sheet of everyday words cannot pull the
# archive into memory.
_CHECK_BATCH = 2000
_CHECK_TEXTS = 50000
_SEP = "\x1f"          # joins a row's checks and examples in one staged column
_CHECK_SAVE_SQL = """
    UPDATE word_bank_import_rows r
       SET hold = v.hold, check_codes = v.codes, checks = v.checks,
           in_transcripts = v.n_in, correct_in_transcripts = v.n_correct,
           would_change = v.change, examples = v.examples
      FROM (VALUES %s) AS v(row_no, hold, codes, checks, n_in, n_correct,
                            change, examples)
     WHERE r.job_id = {job} AND r.row_no = v.row_no"""


# Check workers, each over its own stretch of rows on its own connections. A
# sheet at the Excel limit is two million FTS lookups; one worker took ~26 min.
CHECK_WORKERS = 4


def _check_staged(con, job):
    """Try every row the save would write against the transcripts of its
    language (_check_one), in batches, results back into staging."""
    lo, hi, n = con.execute(
        """SELECT COALESCE(MIN(row_no), 0), COALESCE(MAX(row_no), -1), COUNT(*)
             FROM word_bank_import_rows
            WHERE job_id=%s AND action IN ('new','update')""", (job["id"],)).fetchone()
    job["to_check"], job["checked"] = n, 0
    if not n:
        return
    step = (hi - lo) // CHECK_WORKERS + 1
    spans = [(a, min(a + step - 1, hi)) for a in range(lo, hi + 1, step)]
    lock, errors = threading.Lock(), []

    def worker(a, b):
        try:
            with db.reader():
                wcon = db.get_con()
                try:
                    _check_span(wcon, job, a, b, lock)
                finally:
                    wcon.close()
        except Exception as exc:
            errors.append(exc)

    threads = [threading.Thread(target=worker, args=span, daemon=True)
               for span in spans]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    if errors:
        raise errors[0]


def _check_span(con, job, first, last, lock):
    """One worker's rows, first..last by row number."""
    n_correct = {}       # (correct, language) -> chunks; a sheet repeats its targets
    after = first - 1
    cur = con.raw.cursor()
    save = pg_sql.SQL(_CHECK_SAVE_SQL).format(job=pg_sql.Literal(job["id"]))
    while True:
        batch = con.execute(
            """SELECT row_no, language, wrong, correct FROM word_bank_import_rows
                WHERE job_id=%s AND action IN ('new','update')
                  AND row_no > %s AND row_no <= %s
                ORDER BY row_no LIMIT %s""",
            (job["id"], after, last, _CHECK_BATCH)).fetchall()
        if not batch:
            break
        after = batch[-1][0]
        wrong_ids = _fts_ids({(w, l) for _r, l, w, _c in batch})
        if len(n_correct) > 500000:
            n_correct.clear()
        need = {(c, l) for _r, l, _w, c in batch if (c, l) not in n_correct}
        n_correct.update({k: len(v) for k, v in _fts_ids(need).items()})
        out, i = [], 0
        while i < len(batch):
            group, ids = [], set()
            while i < len(batch) and (not group or len(ids) < _CHECK_TEXTS):
                group.append(batch[i])
                ids.update(wrong_ids[(batch[i][2], batch[i][1])])
                i += 1
            texts = {}
            idl = list(ids)
            for k in range(0, len(idl), 5000):
                for t in db.query("SELECT id, text FROM segments WHERE id = ANY(%s)",
                                  (idl[k:k + 5000],)):
                    texts[t["id"]] = t["text"] or ""
            for row_no, lang, wrong, correct in group:
                c = _check_one(wrong, correct, wrong_ids[(wrong, lang)],
                               n_correct[(correct, lang)], texts)
                out.append((row_no, 1 if c["checks"] else 0,
                            ",".join(c["check_codes"]), _SEP.join(c["checks"]),
                            c["in_transcripts"], c["correct_in_transcripts"],
                            c["would_change"], _SEP.join(c["examples"])))
        # execute_values takes one placeholder, the VALUES list; the job id
        # goes in as a quoted literal.
        execute_values(cur, save, out, page_size=len(out))
        con.commit()
        with lock:
            job["checked"] += len(batch)


# Rows that will actually be switched on and applied to the past: new rows
# that pass, and changed rows that pass on a pair that is on now (the save
# never switches an operator's disabled pair back on).
_GOES_LIVE = ("action IN ('new','update') AND hold = 0 "
              "AND (was_enabled IS NULL OR was_enabled = 1)")
_RANK = ("CASE WHEN action = 'skipped' THEN 0 WHEN hold = 1 THEN 1 "
         "WHEN warn <> '' THEN 2 ELSE 3 END")
PREVIEW_ROWS = 300


def _summary(con, job):
    """The preview: totals, and the rows worth reading first (at most
    PREVIEW_ROWS — skipped, then held, then warned, then the rest)."""
    jid = job["id"]
    counts = {"new": 0, "update": 0, "unchanged": 0, "skipped": 0}
    held = warnings = rows = 0
    for action, n, h, w in con.execute(
            """SELECT action, COUNT(*), SUM(hold), SUM(CASE WHEN warn <> '' THEN 1 ELSE 0 END)
                 FROM word_bank_import_rows WHERE job_id=%s GROUP BY action""",
            (jid,)).fetchall():
        counts[action] = n
        held += h or 0
        warnings += w or 0
        rows += n
    by_language = {l: n for l, n in con.execute(
        """SELECT language, COUNT(*) FROM word_bank_import_rows
            WHERE job_id=%s AND language <> '' GROUP BY language""", (jid,)).fetchall()}
    by_check = {c: n for c, n in con.execute(
        """SELECT code, COUNT(*) FROM word_bank_import_rows,
                  unnest(string_to_array(NULLIF(check_codes, ''), ',')) AS code
            WHERE job_id=%s GROUP BY code""", (jid,)).fetchall()}
    live, live_change = con.execute(
        f"""SELECT COUNT(*), COALESCE(SUM(would_change), 0)
              FROM word_bank_import_rows WHERE job_id=%s AND {_GOES_LIVE}""",
        (jid,)).fetchone()
    shown = [_row_out(r) for r in con.execute(
        f"""SELECT row_no, wrong, correct, english, language, action, reason, warn,
                   hold, check_codes, checks, in_transcripts, correct_in_transcripts,
                   would_change, examples, was_enabled
              FROM word_bank_import_rows WHERE job_id=%s
             ORDER BY {_RANK}, row_no LIMIT %s""", (jid, PREVIEW_ROWS)).fetchall()]
    return {
        "ok": True,
        "filename": job["filename"],
        "languages": by_language,
        "counts": {**counts, "rows": rows, "held": held, "warnings": warnings},
        "checks": by_check,
        "scan_cap": CHECK_SCAN_CAP,
        "truncated_at": IMPORT_MAX_ROWS if job.get("cut") else 0,
        "live": live,
        "live_would_change": live_change,
        "review_rows": counts["skipped"] + con.execute(
            """SELECT COUNT(*) FROM word_bank_import_rows
                WHERE job_id=%s AND action <> 'skipped' AND (hold = 1 OR warn <> '')""",
            (jid,)).fetchone()[0],
        "rows": shown,
    }


def _row_out(r):
    (row_no, wrong, correct, english, lang, action, reason, warn, hold, codes,
     checks, n_in, n_correct, change, examples, was_enabled) = r
    checked = action in ("new", "update")
    return {"row": row_no, "wrong": wrong, "correct": correct, "english": english,
            "language": lang, "action": action, "reason": reason, "warn": warn,
            "hold": bool(hold), "was_enabled": None if was_enabled is None else bool(was_enabled),
            "check_codes": codes.split(",") if codes else [],
            "checks": checks.split(_SEP) if checks else [],
            "examples": examples.split(_SEP) if examples else [],
            "in_transcripts": n_in if checked else None,
            "correct_in_transcripts": n_correct if checked else None,
            "would_change": change if checked else None,
            "goes_live": bool(checked and not hold and was_enabled != 0)}


# ---- save ------------------------------------------------------------------

_SAVE_BLOCK = 50000
_SAVE_SQL = """
    INSERT INTO word_bank (language, wrong_word, correct_word, english_spelling,
                           source, enabled, review_note, created_at, updated_at)
    SELECT language, wrong, correct, NULLIF(english, ''), 'upload',
           CASE WHEN hold = 1 THEN 0 ELSE 1 END,
           CASE WHEN hold = 1 THEN replace(checks, %(sep)s, '; ') END,
           %(now)s, %(now)s
      FROM word_bank_import_rows
     WHERE job_id = %(job)s AND action IN ('new', 'update')
       AND row_no >= %(lo)s AND row_no < %(hi)s
    ON CONFLICT(language, wrong_word) DO UPDATE SET
         correct_word = excluded.correct_word,
         -- Table-qualified on both sides: inside DO UPDATE the target row and
         -- `excluded` are both in scope and a bare column name is ambiguous.
         english_spelling = COALESCE(NULLIF(excluded.english_spelling, ''),
                                     word_bank.english_spelling),
         source = COALESCE(word_bank.source, excluded.source),
         -- An upload never switches a pair ON, but one that fails the checks
         -- switches it OFF: the sheet has just made it into something nobody
         -- has read.
         enabled = CASE WHEN excluded.review_note IS NULL
                        THEN word_bank.enabled ELSE 0 END,
         review_note = excluded.review_note,
         updated_at = excluded.updated_at
    RETURNING id, enabled"""


def _save_staged(con, job):
    """Write the planned rows into word_bank, a block of rows at a time.
    Returns the ids of the pairs that are switched ON after it."""
    lo_row, hi_row, total = con.execute(
        """SELECT COALESCE(MIN(row_no), 0), COALESCE(MAX(row_no), -1), COUNT(*)
             FROM word_bank_import_rows
            WHERE job_id=%s AND action IN ('new','update')""", (job["id"],)).fetchone()
    job.update(save_total=total, saved=0)
    live, now = [], db.now_iso()
    for lo in range(lo_row, hi_row + 1, _SAVE_BLOCK):
        got = con.execute(_SAVE_SQL, {"job": job["id"], "lo": lo, "hi": lo + _SAVE_BLOCK,
                                      "now": now, "sep": _SEP}).fetchall()
        con.commit()
        live.extend(i for i, enabled in got if enabled)
        job["saved"] += len(got)
    invalidate()
    return live


# ---- jobs --------------------------------------------------------------------
#
# A sheet at the Excel limit takes minutes to check, so the upload is a job the
# page follows rather than a request it waits on: POST the file (a job starts
# reading and checking it), poll it, then save it or discard it. The file lives
# on disk only until it has been read; the rows live in word_bank_import_rows
# until the job is discarded, replaced or two hours old.

JOB_TTL = 2 * 3600
_JOBS_KEPT = 3
_jobs = {}
_jobs_lock = threading.Lock()
_WORKING = ("reading", "checking", "saving")


def _drop_job_rows(job_ids):
    if not job_ids:
        return
    con = db.get_con()
    try:
        con.execute("DELETE FROM word_bank_import_rows WHERE job_id = ANY(%s)",
                    (list(job_ids),))
        con.commit()
    finally:
        con.close()


def _expire_jobs(keep=None):
    """Forget finished jobs past JOB_TTL or beyond the newest _JOBS_KEPT, and
    staged rows no job in this process owns (a restart's leftovers) — except a
    command-line import's ("cli-…"), which may be running in another process
    and always drops its own rows when it ends."""
    now = time.time()
    with _jobs_lock:
        done = sorted((j for j in _jobs.values() if j["phase"] not in _WORKING
                       and j["id"] != keep), key=lambda j: -j["touched"])
        gone = [j["id"] for k, j in enumerate(done)
                if k >= _JOBS_KEPT or now - j["touched"] > JOB_TTL]
        for jid in gone:
            _unlink(_jobs.pop(jid).get("path"))
        alive = list(_jobs)
    con = db.get_con()
    try:
        con.execute("DELETE FROM word_bank_import_rows WHERE job_id <> ALL(%s) "
                    "AND job_id NOT LIKE 'cli-%%'", (alive,))
        con.commit()
    finally:
        con.close()


def _new_job(path, filename, prefix=""):
    with _jobs_lock:
        busy = [j for j in _jobs.values() if j["phase"] in _WORKING]
        if busy:
            doing = {"reading": "read", "checking": "checked",
                     "saving": "saved"}[busy[0]["phase"]]
            raise BadUpload(f"“{busy[0]['filename']}” is still being "
                            f"{doing} — wait for it to finish")
        job = {"id": prefix + uuid.uuid4().hex, "filename": filename or "upload",
               "path": path, "phase": "reading", "read": 0, "to_check": 0,
               "checked": 0, "save_total": 0, "saved": 0, "cut": False,
               "error": None, "report": None, "result": None,
               "started": time.time(), "touched": time.time()}
        _jobs[job["id"]] = job
    return job


def _run_check(job):
    """Read, plan and check one upload. Runs in the job's thread."""
    try:
        with db.reader():
            con = db.get_con()
            try:
                state = {}
                _stage(con, job, _entries(job["path"], job["filename"], state))
                job["cut"] = bool(state.get("cut"))
                _unlink(job.pop("path", None))
                job["phase"] = "checking"
                _plan_staged(con, job)
                _check_staged(con, job)
                job["report"] = _summary(con, job)
            finally:
                con.close()
        job["phase"] = "ready"
    except BadUpload as exc:
        job.update(phase="failed", error=str(exc))
    except Exception as exc:
        _log("import check error:\n" + traceback.format_exc())
        job.update(phase="failed", error=f"the file could not be checked "
                                         f"({type(exc).__name__})")
    finally:
        _unlink(job.pop("path", None))
        job["touched"] = time.time()
        if job["phase"] == "failed":
            _drop_job_rows([job["id"]])


def _run_save(job, apply_to_past=True, keep_ids=False):
    """Save a checked upload. The pairs it switches on change nothing until
    somebody sweeps them (WORDBANK_AUTO_UPLOAD_SWEEP=1 restores the sweep on
    save); result["past"]["skipped"] says so, and the page repeats it.
    keep_ids keeps the switched-on ids on the job (import_pairs returns them);
    a page-started job does not hold a million ids for two hours."""
    try:
        con = db.get_con()
        try:
            live = _save_staged(con, job)
        finally:
            con.close()
        past = None
        if live and apply_to_past and AUTO_UPLOAD_SWEEP:
            n, err = start_bulk_retro(live, origin="upload", label=job["filename"])
            past = {"pairs": n, "error": err}
        elif live and apply_to_past:
            # Switched on, past left alone: the pairs are in the bank and the
            # operator sweeps them when they have read what the check said
            # each one would change. See the switches at the head of the file.
            past = {"pairs": 0, "error": None, "skipped": True}
        c = job["report"]["counts"]
        _log(f"import: {job['saved']} pair(s) written from {job['filename']} "
             f"({c['new']} new, {c['update']} updated, {c['skipped']} skipped, "
             f"{c['held']} held for review)")
        job["result"] = {"written": job["saved"], "live": len(live), "past": past,
                         "live_ids": live if keep_ids else None}
        job["phase"] = "saved"
    except Exception as exc:
        _log("import save error:\n" + traceback.format_exc())
        job.update(phase="failed", error=f"saving stopped part-way "
                                         f"({type(exc).__name__}) — rows before "
                                         "that point are in the bank")
    finally:
        job["touched"] = time.time()


def start_import(src, filename=""):
    """Start checking an upload. `src` is a path to take over, or bytes.

    Returns the job's status; raises BadUpload when another upload is still
    being checked or saved.
    """
    path = _spool(src, filename) if isinstance(src, (bytes, bytearray)) else src
    try:
        job = _new_job(path, filename)
    except BadUpload:
        _unlink(path)
        raise
    _expire_jobs(keep=job["id"])
    threading.Thread(target=_run_check, args=(job,), daemon=True).start()
    return import_status(job["id"])


def import_status(job_id):
    job = _jobs.get(job_id)
    if not job:
        return None
    job["touched"] = time.time()
    out = {k: job[k] for k in ("id", "filename", "phase", "read", "to_check",
                               "checked", "save_total", "saved", "error")}
    out["elapsed"] = round(time.time() - job["started"])
    # The full preview once, when it is ready; after that only its totals, so
    # polling a save does not resend 300 rows a second.
    if job["report"]:
        out["report"] = (job["report"] if job["phase"] == "ready" else
                         {k: v for k, v in job["report"].items() if k != "rows"})
    if job["result"]:
        out["result"] = {k: v for k, v in job["result"].items() if k != "live_ids"}
    return out


def save_import(job_id):
    """Start saving a checked upload. (status, error)."""
    with _jobs_lock:
        job = _jobs.get(job_id)
        if not job:
            return None, "this upload has expired — choose the file again"
        if job["phase"] != "ready":
            return None, f"this upload is {job['phase']}, not ready to save"
        job["phase"] = "saving"
    threading.Thread(target=_run_save, args=(job,), daemon=True).start()
    return import_status(job_id), None


def discard_import(job_id):
    with _jobs_lock:
        job = _jobs.get(job_id)
        if not job or job["phase"] in _WORKING:
            return False
        _jobs.pop(job_id)
    _drop_job_rows([job_id])
    return True


REVIEW_HEADERS = ("Row", "Wrong Spelling", "Correct Spelling", "English Spelling",
                  "Language", "Status", "Reason", "In transcripts",
                  "Correct spelling in transcripts", "Would change",
                  "Example 1", "Example 2")


def write_review_xlsx(job_id, out_path):
    """Every row of an upload that needs a person — skipped, held for review,
    or carrying a warning — with its reason and example chunks, as .xlsx.

    The preview shows PREVIEW_ROWS of them; a sheet at the Excel limit can hold
    hundreds of thousands, and this is where all of them can be read. Streamed
    from staging through a server-side cursor into a write-only workbook.
    Returns the row count, or None when the job is unknown.
    """
    import openpyxl
    if job_id not in _jobs:
        return None
    wb = openpyxl.Workbook(write_only=True)
    ws = wb.create_sheet("Rows to review")
    ws.append(list(REVIEW_HEADERS))
    n = 0
    con = db.get_con()
    try:
        cur = con.raw.cursor(name="wordbank_review")
        cur.itersize = 20000
        cur.execute(
            f"""SELECT row_no, wrong, correct, english, language, action, reason,
                       warn, hold, checks, in_transcripts, correct_in_transcripts,
                       would_change, examples
                  FROM word_bank_import_rows
                 WHERE job_id = %s AND (action = 'skipped' OR hold = 1 OR warn <> '')
                 ORDER BY {_RANK}, row_no""", (job_id,))
        for (row_no, wrong, correct, english, lang, action, reason, warn, hold,
             checks, n_in, n_correct, change, examples) in cur:
            status = ("Skipped" if action == "skipped" else
                      "Held — saved switched off" if hold else "Check")
            why = " · ".join(x for x in [reason, warn] + (checks.split(_SEP) if checks else [])
                             if x)
            ex = (examples.split(_SEP) if examples else []) + ["", ""]
            ws.append([row_no, wrong, correct, english, lang, status, why,
                       n_in, n_correct, change, ex[0], ex[1]])
            n += 1
        cur.close()
    finally:
        con.close()
    wb.save(out_path)
    return n


def import_pairs(data, filename="", dry_run=True, apply_to_past=True):
    """Read a filled-in template and (unless dry_run) add it to the bank —
    the whole job in the caller's thread, for the command line and tests.

    Saving writes pairs and nothing else. A pair that ends up switched on is
    ready to be swept through the archive (start_bulk_retro) and is not swept
    until somebody asks — nor are new transcripts corrected with it, unless
    the switches at the head of this file have been turned back on. Rows held
    by the checks are saved off, and switching one on later still only marks
    it enabled. apply_to_past=False also returns the switched-on ids as
    live_ids, for a caller that means to sweep them itself.

    Raises BadUpload when the file itself is unreadable or has no Language
    column. Anything wrong with an individual ROW is reported, never raised:
    one mistyped line out of two hundred should cost that line, not the upload.
    """
    job = _new_job(_spool(data, filename), filename, prefix="cli-")
    try:
        _run_check(job)
        if job["phase"] == "failed":
            raise BadUpload(job["error"])
        rep = dict(job["report"], dry_run=bool(dry_run), written=0, live_ids=[],
                   past=None)
        if not dry_run:
            job["phase"] = "saving"
            _run_save(job, apply_to_past, keep_ids=True)
            if job["phase"] == "failed":
                raise RuntimeError(job["error"])
            res = job["result"]
            rep.update(written=res["written"], past=res["past"],
                       live_ids=res["live_ids"] or [])
        return rep
    finally:
        with _jobs_lock:
            _jobs.pop(job["id"], None)
        _drop_job_rows([job["id"]])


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
    ("• A row that passes starts enabled. Enabled means ready, not applied: "
     "no transcript is changed until someone presses “Apply to past” on the "
     "row, or “Apply all to past” over the bank. The check has already "
     "counted what each row would change, so read that first. “Undo this "
     "sweep” takes the past back afterwards.", False),
    ("• A row that fails a check is saved switched OFF, and switching it on "
     "still changes no transcript by itself. The page lists held rows first, "
     "and all of them can be downloaded as a sheet.", False),
    ("• Up to 1,048,575 rows — as many as one Excel sheet holds. A big sheet "
     "takes minutes to check; the page shows how far it has got.", False),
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
            rep = import_pairs(fh.read(), path, dry_run="--apply" not in sys.argv,
                               apply_to_past=False)
        # --apply writes the pairs. Sweeping the archive is a second, louder
        # ask: --sweep. One flag used to do both, and the difference between
        # "2,000 rows written" and "2,000 rows rewriting 400,000 segments" is
        # not something a reader of the command line should have to know.
        if "--sweep" in sys.argv:
            for bid in rep["live_ids"]:      # in the foreground: see import_pairs
                retro_apply(bid)
        elif rep["live_ids"]:
            print(f"{len(rep['live_ids'])} pair(s) switched on, archive "
                  f"untouched — add --sweep, or use Apply to past on the page.")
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
              "       python wordbank.py import <file.xlsx> [--apply] [--sweep]")
