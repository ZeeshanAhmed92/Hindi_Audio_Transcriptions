"""LLM name-review jobs, and the approve pipeline they feed.

A review job is one paid submission: "these channels, this air-time range".
It sends the segments to llm_correct in batches and writes what survives the
guardrails to `name_findings` as PENDING — nothing is applied to a transcript
until a human approves it on the Reports page.

Progress is STORED on the job row rather than derived (which is how
queue_jobs.py does it). The reason is ownership: a transcription job shares
`slots` with continuous ingest, so a stored counter there could drift when
another job re-runs one of its hours. A review job owns its segments for its
lifetime — nothing else writes llm_reviewed — so a counter cannot lie.

Only one job runs at a time. That is a cost guard, not a throughput
limitation: it makes "how much am I about to spend" answerable. Throughput
comes from LLM_CONCURRENCY batches in flight WITHIN the job instead — the work
is pure network wait, so the parallelism belongs where it costs nothing to
reason about, rather than in overlapping jobs whose combined spend nobody
could predict.
"""
import concurrent.futures as cf
import json
import threading
import time
import traceback
import uuid

import corrections
import db
import llm_correct
import matcher
import wordbank

TERMINAL = ("completed", "cancelled", "error")
# How many individually-unfittable segments a job tolerates before it is
# treated as a bad LLM_MAX_TOKENS rather than bad luck. A handful of dense
# segments in 100k is noise; dozens means the budget is wrong and the job's
# "no findings" would be a lie.
SKIP_CEILING = 20

_run_lock = threading.Lock()
_running_job = None


def _log(msg):
    print(f"[llm_review] {msg}", flush=True)


def _as_prose(segment_id, text):
    """A segment's text with any word-bank history taken back out.

    Cheap and usually a no-op: the marker's shape is checked before the
    findings table is asked anything, so a review over uncorrected transcripts
    — the normal case — costs one substring test per segment.
    """
    if not text or "(" not in text:
        return text
    pairs = corrections.for_segments([segment_id]).get(segment_id) or []
    return wordbank.strip_markers(text, pairs)


def running_job():
    with _run_lock:
        return _running_job


def _dt(v):
    """'2026-07-29T10:00' -> '2026-07-29 10:00:00'."""
    v = (v or "").replace("T", " ").strip()
    if not v:
        return v
    return v if len(v) > 16 else v + ":00"


def _candidate_sql(channels, dt_from, dt_to, language):
    """Segments in range that no review job has looked at yet.

    The per-segment air time is the same expression the transcripts and
    alerts pages use — a segment's time is its slot's air time plus its
    offset, not the slot's hour.
    """
    where = ["sl.language = %s",
             "NOT EXISTS (SELECT 1 FROM llm_reviewed r WHERE r.segment_id = seg.id)"]
    params = [language]
    if channels:
        where.append(f"sl.channel_slug IN ({','.join(['%s'] * len(channels))})")
        params.extend(channels)
    sql = f"""SELECT seg.id, seg.text, seg.slot_id, sl.channel_slug, sl.language,
                     to_char((sl.air_time)::timestamp + make_interval(secs => trunc((seg.start_sec)::numeric)::int), 'YYYY-MM-DD HH24:MI:SS') AS air_time
              FROM segments seg JOIN slots sl ON sl.id = seg.slot_id
              WHERE {' AND '.join(where)}"""
    outer, oparams = [], []
    if dt_from:
        outer.append("air_time >= %s"); oparams.append(dt_from)
    if dt_to:
        outer.append("air_time <= %s"); oparams.append(dt_to)
    w = " AND ".join(outer) if outer else "1=1"
    return f"SELECT * FROM ({sql}) t WHERE {w} ORDER BY air_time, id", params + oparams


# language_stats aggregates every segment in the archive, so it costs ~180 ms
# and grows with the corpus. It is asked for on every load of the Reports page
# and again every 5 s while a review runs, to fill one advisory line ("233,107
# of 453,652 segments not yet reviewed"). A few seconds of staleness there is
# invisible; the query is not. Job PROGRESS does not come through here — that
# is read from the job rows — so the poll keeps reporting live.
LANG_STATS_TTL_SEC = 15.0
_lang_stats = {"at": 0.0, "rows": None}
_lang_stats_lock = threading.Lock()


def language_stats():
    """Per-language segment counts and how many are still unreviewed.

    A review job is scoped to one language because the prompt names the
    language and its script; this is what lets the page offer only the
    languages that actually have transcripts, with the cost of each visible
    up front.
    """
    now = time.monotonic()
    with _lang_stats_lock:
        if _lang_stats["rows"] is not None and now - _lang_stats["at"] < LANG_STATS_TTL_SEC:
            return _lang_stats["rows"]
    rows = db.query(
        """SELECT sl.language,
                  COUNT(*) AS segments,
                  SUM(CASE WHEN r.segment_id IS NULL THEN 1 ELSE 0 END)
                      AS unreviewed
           FROM segments seg
           JOIN slots sl ON sl.id = seg.slot_id
           LEFT JOIN llm_reviewed r ON r.segment_id = seg.id
           GROUP BY sl.language ORDER BY segments DESC""")
    with _lang_stats_lock:
        _lang_stats.update(at=time.monotonic(), rows=rows)
    return rows


def create_job(channels, dt_from, dt_to, language="hindi", label=None):
    """Register a review job and start it. Returns (job_row, error)."""
    language = (language or "").strip().lower()
    if language not in llm_correct.LANGUAGE_SCRIPTS:
        return None, (f"unknown language {language!r} — expected one of "
                      f"{', '.join(llm_correct.LANGUAGE_SCRIPTS)}")
    ok, reason = llm_correct.configured()
    if not ok:
        return None, reason
    with _run_lock:
        if _running_job:
            return None, "a review job is already running"
    dt_from, dt_to = _dt(dt_from), _dt(dt_to)
    sql, params = _candidate_sql(channels, dt_from, dt_to, language)
    total = len(db.query(sql, params))
    if not total:
        return None, (f"no unreviewed {language} segments match that range "
                      "(already-reviewed segments are skipped)")
    job_id = uuid.uuid4().hex[:12]
    spec = {"channels": channels, "from": dt_from, "to": dt_to}
    db.execute(
        """INSERT INTO llm_review_jobs
             (job_id, label, language, spec, provider, model, status,
              segments_total, created_at)
           VALUES (%s,%s,%s,%s,%s,%s,'queued',%s,%s)""",
        (job_id,
         label or f"{language} · {len(channels) or 'all'} channel(s) {dt_from}",
         language, json.dumps(spec),
         # frozen now, not read at display time: a finding must stay
         # attributable to the model that actually produced it
         llm_correct.PROVIDER, llm_correct.MODEL, total, db.now_iso()))
    threading.Thread(target=_run_job, args=(job_id,), daemon=True).start()
    return db.query("SELECT * FROM llm_review_jobs WHERE job_id=%s",
                    (job_id,), one=True), None


def _status(job_id):
    row = db.query("SELECT status FROM llm_review_jobs WHERE job_id=%s",
                   (job_id,), one=True)
    return row["status"] if row else "cancelled"


def _finish(job_id, status, error=None, tokens=(0, 0)):
    db.execute("UPDATE llm_review_jobs SET status=%s, error_msg=%s, "
               "finished_at=%s, cost_usd=%s WHERE job_id=%s",
               (status, error, db.now_iso(),
                llm_correct.cost_usd(tokens[0], tokens[1]), job_id))


def _run_job(job_id):
    global _running_job
    with _run_lock:
        _running_job = job_id
    try:
        job = db.query("SELECT * FROM llm_review_jobs WHERE job_id=%s",
                       (job_id,), one=True)
        spec = json.loads(job["spec"])
        sql, params = _candidate_sql(spec.get("channels"), spec.get("from"),
                                     spec.get("to"), job["language"])
        segs = db.query(sql, params)
        db.execute("UPDATE llm_review_jobs SET status='running', started_at=%s "
                   "WHERE job_id=%s", (db.now_iso(), job_id))
        _log(f"{job_id}: reviewing {len(segs)} segment(s) via "
             f"{job['provider']}/{job['model']}")

        done = findings = tok_in = tok_out = 0
        size = max(1, llm_correct.BATCH_SEGMENTS)
        workers = max(1, llm_correct.CONCURRENCY)
        batches = [segs[i:i + size] for i in range(0, len(segs), size)]
        # list.append is atomic under the GIL, so worker threads can record a
        # skip without a lock; only this thread reads the length.
        skipped = []

        def _review(batch):
            # The HTTP call happens outside any transaction: holding a SQLite
            # write open across a two-minute API call would block ingest.
            # Worker threads do nothing BUT this call — every database write
            # stays on the loop below, so the counters need no lock and no
            # thread can write after the job has been finished.
            try:
                return llm_correct.review_batch(
                    # air_time is 'YYYY-MM-DD HH:MM:SS'; split so the model
                    # gets the broadcast date and clock time as separate
                    # context
                    # A segment the word bank has already fixed carries the
                    # spelling it replaced — जीशान (जिशान) — so that search
                    # can still find the old one. The model must be shown
                    # prose, not that history, or it spends the batch
                    # "correcting" a bracket it was never meant to see.
                    [{"id": s["id"], "text": _as_prose(s["id"], s["text"]),
                      "date": (s["air_time"] or " ").split(" ")[0],
                      "time": (s["air_time"] or " ").split(" ")[-1]}
                     for s in batch],
                    job["language"])
            except llm_correct.LLMTruncated:
                # Segment density varies enormously between batches — a dense
                # business-news block can need 3x the output of an ordinary
                # one. Halving costs an extra call on the rare batch that
                # overruns, where failing would cost the whole job.
                if len(batch) < 2:
                    # A single segment that will not fit however it is split.
                    # Skipping it keeps a ten-hour run alive; the ceiling
                    # checked in the loop below still fails the job loudly if
                    # this is a misconfigured LLM_MAX_TOKENS rather than one
                    # pathological segment — silently reviewing 100k segments
                    # and finding nothing is the outcome this file exists to
                    # prevent.
                    skipped.append(batch[0]["id"])
                    _log(f"{job_id}: segment {batch[0]['id']} does not fit in "
                         f"LLM_MAX_TOKENS={llm_correct.MAX_TOKENS}, skipped")
                    return {}, {"input_tokens": 0, "output_tokens": 0}
                _log(f"{job_id}: batch of {len(batch)} overran the output "
                     f"budget, splitting")
                lo, hi = batch[:len(batch) // 2], batch[len(batch) // 2:]
                r_lo, u_lo = _review(lo)
                r_hi, u_hi = _review(hi)
                r_lo.update(r_hi)
                # The truncated call's own tokens are billed but unreported —
                # the response that would have carried them never parsed.
                return r_lo, {k: u_lo.get(k, 0) + u_hi.get(k, 0)
                              for k in ("input_tokens", "output_tokens")}

        _log(f"{job_id}: {len(batches)} batch(es) of {size}, {workers} in flight")
        ex = cf.ThreadPoolExecutor(max_workers=workers)
        outcome, detail = "completed", None
        try:
            futures = {ex.submit(_review, b): b for b in batches}
            # as_completed yields out of submission order, which is fine: a
            # finding is keyed by its segment, and `done` counts segments
            # rather than tracking a position in the list.
            for fut in cf.as_completed(futures):
                if _status(job_id) == "cancelled":
                    outcome = "cancelled"
                    break
                try:
                    results, usage = fut.result()
                except llm_correct.LLMError as e:
                    outcome, detail = "error", str(e)
                    break
                if len(skipped) > SKIP_CEILING:
                    outcome = "error"
                    detail = (f"{len(skipped)} segments did not fit in "
                              f"LLM_MAX_TOKENS={llm_correct.MAX_TOKENS} — "
                              f"raise it rather than trusting these results")
                    break
                batch = futures[fut]
                tok_in += usage.get("input_tokens", 0)
                tok_out += usage.get("output_tokens", 0)
                findings += _store(job, batch, results)
                done += len(batch)
                db.execute("""UPDATE llm_review_jobs SET segments_done=%s,
                                findings_count=%s, input_tokens=%s, output_tokens=%s
                              WHERE job_id=%s""",
                           (done, findings, tok_in, tok_out, job_id))
        finally:
            # Drop everything still queued; requests already in flight are
            # abandoned rather than waited on, so a cancel takes effect in
            # seconds instead of a full batch's latency.
            ex.shutdown(wait=False, cancel_futures=True)

        _finish(job_id, outcome, detail, (tok_in, tok_out))
        skip_note = f", {len(skipped)} skipped" if skipped else ""
        if outcome == "completed":
            _log(f"{job_id}: done — {findings} finding(s) over "
                 f"{done} segment(s){skip_note}")
        else:
            _log(f"{job_id}: {outcome} after {done} segment(s){skip_note}"
                 + (f" — {detail}" if detail else ""))
    except Exception:
        _log("job error:\n" + traceback.format_exc())
        try:
            _finish(job_id, "error", "internal error, see Logs/dashboard.log")
        except Exception:
            pass
    finally:
        with _run_lock:
            _running_job = None


def _store(job, batch, results):
    """Write one batch's findings, and mark the batch reviewed either way —
    a segment with no misspelling has been paid for and must not be re-sent."""
    now = db.now_iso()
    n = 0
    con = db.get_con()
    try:
        for seg in batch:
            for p in results.get(seg["id"], []):
                cur = con.execute(
                    """INSERT INTO name_findings
                         (segment_id, slot_id, channel_slug, air_time, language,
                          word_index, char_start, wrong_word, correct_word,
                          entity_type, source, provider, model, job_id,
                          status, created_at)
                       VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,'llm',%s,%s,%s,'pending',%s)
                           ON CONFLICT DO NOTHING""",
                    (seg["id"], seg["slot_id"], seg["channel_slug"],
                     seg["air_time"], seg["language"], p["word_index"],
                     p["char_start"], p["wrong_word"], p["correct_word"],
                     p["entity_type"], job["provider"], job["model"],
                     job["job_id"], now))
                n += cur.rowcount
            con.execute("INSERT INTO llm_reviewed "
                        "(segment_id, job_id, model, reviewed_at) VALUES (%s,%s,%s,%s) "
                        "ON CONFLICT (segment_id) DO UPDATE SET "
                        "job_id=EXCLUDED.job_id, model=EXCLUDED.model, "
                        "reviewed_at=EXCLUDED.reviewed_at",
                        (seg["id"], job["job_id"], job["model"], now))
        con.commit()
    finally:
        con.close()
    return n


def cancel_job(job_id):
    row = db.query("SELECT status FROM llm_review_jobs WHERE job_id=%s",
                   (job_id,), one=True)
    if not row:
        return False, "not found"
    if row["status"] in TERMINAL:
        return False, f"job is already {row['status']}"
    # The runner re-reads status between batches; the in-flight call finishes.
    db.execute("UPDATE llm_review_jobs SET status='cancelled' WHERE job_id=%s",
               (job_id,))
    return True, ""


def delete_job(job_id):
    """Erase a finished job: its row, its unreviewed findings, and its claim
    on the segments it looked at. Returns (result, error).

    Findings the operator already APPLIED survive. They are not suggestions
    any more — they are the audit record of a rewrite that really happened to
    a transcript, and the word_bank row each one created still points back at
    it by source_finding_id.

    Dropping llm_reviewed is the part that carries weight: those rows are the
    only thing stopping a segment being sent to the model twice, so deleting a
    job puts its segments back in scope at full price. That is exactly what
    you want for a job that errored halfway — its partial pass is worth
    re-running — but it is why this refuses to touch a job that is still
    alive, and why the page confirms before calling it.
    """
    row = db.query("SELECT status FROM llm_review_jobs WHERE job_id=%s",
                   (job_id,), one=True)
    if not row:
        return None, "not found"
    if row["status"] not in TERMINAL:
        return None, f"job is {row['status']} — cancel it before deleting"
    con = db.get_con()
    try:
        dropped = con.execute("DELETE FROM name_findings WHERE job_id=%s "
                              "AND status='pending'", (job_id,)).rowcount
        kept = con.execute("SELECT COUNT(*) c FROM name_findings WHERE job_id=%s",
                           (job_id,)).fetchone()["c"]
        reopened = con.execute("DELETE FROM llm_reviewed WHERE job_id=%s",
                               (job_id,)).rowcount
        con.execute("DELETE FROM llm_review_jobs WHERE job_id=%s", (job_id,))
        con.commit()
    finally:
        con.close()
    _log(f"{job_id}: deleted — {dropped} pending finding(s) dropped, "
         f"{kept} applied kept, {reopened} segment(s) reviewable again")
    return {"job_id": job_id, "findings_deleted": dropped,
            "findings_kept": kept, "segments_reopened": reopened}, None


# --------------------------------------------------------------------------
# approve / reject
# --------------------------------------------------------------------------

def apply_finding(finding_id):
    """Approve one finding: rewrite the segment, remember the pair.

    Returns (result, error). result["applied"] is False with a "stale" reason
    when the word is no longer there as a whole word — which happens when an
    earlier approval already rewrote it, or the slot was re-transcribed.
    """
    f = db.query("SELECT * FROM name_findings WHERE id=%s", (finding_id,), one=True)
    if not f:
        return None, "not found"
    if f["status"] != "pending":
        return None, f"finding is already {f['status']}"
    now = db.now_iso()
    con = db.get_con()
    try:
        seg = con.execute("SELECT text, corrected_text FROM segments WHERE id=%s",
                          (f["segment_id"],)).fetchone()
        if not seg:
            con.execute("UPDATE name_findings SET status='rejected', reviewed_at=%s "
                        "WHERE id=%s", (now, finding_id))
            con.commit()
            return {"applied": False, "reason": "segment no longer exists"}, None
        old = seg["text"]
        # Located by whole-word search, not by the stored char_start: offsets
        # go stale the moment any other correction touches the segment, and a
        # blind offset-based splice would corrupt the text.
        _, n = wordbank.replace_in_segment(con, f["segment_id"], old,
                                           seg["corrected_text"],
                                           f["wrong_word"], f["correct_word"])
        if not n:
            con.execute("UPDATE name_findings SET status='rejected', reviewed_at=%s "
                        "WHERE id=%s", (now, finding_id))
            con.commit()
            return {"applied": False,
                    "reason": "word is no longer in this segment"}, None
        con.execute("""UPDATE name_findings SET status='applied', original_text=%s,
                         reviewed_at=%s, applied_at=%s WHERE id=%s""",
                    (old, now, now, finding_id))
        con.execute(
            """INSERT INTO word_bank (language, wrong_word, correct_word,
                    entity_type, source_finding_id, created_at, updated_at)
               VALUES (%s,%s,%s,%s,%s,%s,%s)
               ON CONFLICT(language, wrong_word) DO UPDATE SET
                    correct_word=excluded.correct_word,
                    -- Table-qualified, not bare. Inside DO UPDATE both the
                    -- target row and `excluded` are in scope, so an unqualified
                    -- `entity_type` here is ambiguous to Postgres and the
                    -- INSERT fails outright — SQLite resolved it to the target
                    -- row and this survived the migration untested, because
                    -- the COALESCE only runs on a SECOND approval of the same
                    -- (language, wrong_word) pair.
                    entity_type=COALESCE(excluded.entity_type,
                                         word_bank.entity_type),
                    enabled=1, updated_at=excluded.updated_at""",
            (f["language"], f["wrong_word"], f["correct_word"],
             f["entity_type"], finding_id, now, now))
        con.commit()
    finally:
        con.close()
    wordbank.invalidate()
    # A corrected name may now hit a keyword the misspelling never did.
    try:
        matcher.match_slot(f["slot_id"])
    except Exception:
        _log("post-approve matcher error:\n" + traceback.format_exc())
    return {"applied": True, "replacements": n}, None


def reject_finding(finding_id):
    _, n = db.execute("UPDATE name_findings SET status='rejected', reviewed_at=%s "
                      "WHERE id=%s AND status='pending'",
                      (db.now_iso(), finding_id))
    return (True, "") if n else (False, "not found or already reviewed")


def apply_pair(wrong, correct, language):
    """Approve every pending finding for one wrong->correct pair.

    The report groups by pair because the same misspelling usually shows up in
    many segments and reviewing it once is the point.
    """
    ids = [r["id"] for r in db.query(
        """SELECT id FROM name_findings WHERE status='pending'
             AND wrong_word=%s AND correct_word=%s AND language=%s
           ORDER BY id""", (wrong, correct, language))]
    applied = stale = 0
    for fid in ids:
        res, err = apply_finding(fid)
        if err or not res:
            continue
        if res.get("applied"):
            applied += 1
        else:
            stale += 1
    return {"applied": applied, "stale": stale, "total": len(ids)}
