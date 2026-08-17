"""Queue jobs: turn a channels x dates x hours request into queued work.

A job does not own its work. It resolves a request against the recorder,
registers each matching hour as a row in `slots` (the same table continuous
ingest feeds from), and records the membership in `job_slots`. One dispatcher
then drains `slots` for everything, so manual jobs and continuous ingest can
never fight over the worker pool.

Because membership is a join table and progress is derived by counting the
job's slots, the numbers cannot drift: there is no completed/total counter to
get out of step.

Named queue_jobs rather than queue to avoid shadowing the stdlib `queue`
module that ingest imports.
"""
import json
import uuid
from datetime import datetime

import db
import ingest
import recorder_client as rec

# Explicitly requested work outranks the rolling backfill, which is usually
# two days deep and would otherwise make a job wait behind it.
JOB_PRIORITY = 10


def _ymd(date_str: str) -> str:
    """'2026-07-28' or '20260728' -> '20260728' (how slots.date is stored)."""
    return date_str.replace("-", "")


def _dash(date_str: str) -> str:
    """'20260728' or '2026-07-28' -> '2026-07-28' (what the recorder wants)."""
    d = date_str.replace("-", "")
    return f"{d[:4]}-{d[4:6]}-{d[6:8]}"


def _hms(sec: int) -> str:
    return f"{sec // 3600:02d}:{(sec % 3600) // 60:02d}:{sec % 60:02d}"


def resolve(channels, dates, hours=None):
    """Ask the recorder which slots actually exist for this request.

    Returns (candidates, problems). Each candidate is a dict ready for
    upsert_slot. `hours` filters on the HH prefix of the basename, matching
    the legacy /transcribe `times` semantics (["09","10"] -> those hours).

    Applies the same availability predicate as continuous discovery, so a job
    can never queue an hour that is still recording or has no file yet.
    """
    candidates, problems = [], []
    for slug in channels:
        for date in dates:
            try:
                slots = rec.recording_slots(slug, _dash(date))
            except rec.RecorderUnavailable as e:
                problems.append(f"{slug} {date}: recorder unavailable ({e})")
                continue
            found = 0
            for s in slots:
                if not s.get("has_file") or s.get("in_progress") or s.get("is_live"):
                    continue
                basename = ingest._basename_for(s["slot_start_sec"])
                if hours and not any(basename.startswith(h) for h in hours):
                    continue
                candidates.append({
                    "channel_slug": slug,
                    "date": _ymd(date),
                    "basename": basename,
                    "air_time": f"{_dash(date)} {_hms(s['slot_start_sec'])}",
                    "duration_sec": s.get("duration_sec"),
                })
                found += 1
            if not found:
                problems.append(f"{slug} {date}: no finished recordings matched")
    return candidates, problems


def create_job(channels, dates, hours=None, language="hindi",
               mode="skip_done", label=None):
    """Create a job and queue its slots.

    mode:
      skip_done — leave already-transcribed hours alone (default). They still
                  count toward the job so its progress reads 100%.
      redo      — purge the existing transcript and transcribe again.

    A language that disagrees with an existing slot row forces a redo for that
    slot: the stored transcript came from a different acoustic model, so
    keeping it while claiming the new language would be wrong.
    """
    if mode not in ("skip_done", "redo"):
        raise ValueError("mode must be skip_done or redo")
    if not channels or not dates:
        raise ValueError("channels and dates are both required")

    candidates, problems = resolve(channels, dates, hours)
    if not candidates:
        return None, problems

    job_id = str(uuid.uuid4())
    now = db.now_iso()
    queued = skipped = 0

    spec = {"channels": list(channels), "dates": list(dates),
            "hours": list(hours) if hours else None, "mode": mode}

    con = db.get_con()
    try:
        # The job row goes in first: job_slots has a foreign key to it, and
        # foreign keys are enforced (db.get_con sets PRAGMA foreign_keys=ON).
        # Totals are corrected once the slots are known.
        con.execute(
            """INSERT INTO queue_jobs
                 (job_id, label, language, spec, total_slots, skipped,
                  status, created_at)
               VALUES (%s,%s,%s,%s,0,0,'queued',%s)""",
            (job_id, label or _default_label(channels, dates, hours), language,
             json.dumps(spec), now))
        con.commit()

        for c in candidates:
            slot_id = ingest.upsert_slot(
                con, c["channel_slug"], c["date"], c["basename"],
                c["air_time"], language,
                duration_sec=c["duration_sec"], priority=JOB_PRIORITY)
            if slot_id is None:
                continue

            row = con.execute(
                "SELECT status, language FROM slots WHERE id=%s",
                (slot_id,)).fetchone()
            lang_changed = (row["language"] or "") != language
            done = row["status"] == "done"

            if done and mode == "skip_done" and not lang_changed:
                skipped += 1
            else:
                if done or lang_changed:
                    # Replace, never append: without the purge the old
                    # segments would sit alongside the new ones.
                    db.purge_slot_segments(con, slot_id)
                con.execute(
                    """UPDATE slots
                         SET status='pending', language=%s, attempts=0,
                             error_msg=NULL, priority=%s, updated_at=%s,
                             started_at=NULL, finished_at=NULL, proc_sec=NULL
                       WHERE id=%s""",
                    (language, JOB_PRIORITY, now, slot_id))
                queued += 1

            con.execute(
                "INSERT INTO job_slots (job_id, slot_id, added_at) "
                "VALUES (%s,%s,%s) ON CONFLICT DO NOTHING",
                (job_id, slot_id, now))
            # Commit per slot rather than once at the end. A redo over a full
            # day of several channels would otherwise hold a write lock across
            # tens of thousands of segment deletes, and the dispatcher's own
            # writes would time out behind it. Partial progress is safe: slots
            # are independent, and re-submitting the same request is idempotent
            # and simply finishes the rest.
            con.commit()

        con.execute(
            "UPDATE queue_jobs SET total_slots=%s, skipped=%s, status=%s WHERE job_id=%s",
            (len(candidates), skipped,
             "completed" if queued == 0 else "queued", job_id))
        if queued == 0:
            # Nothing to transcribe — everything requested was already done.
            con.execute(
                "UPDATE queue_jobs SET started_at=%s, finished_at=%s, wall_sec=0 "
                "WHERE job_id=%s", (now, now, job_id))
        con.commit()
    finally:
        con.close()

    return job_id, problems


def requeue_failed(slot_ids=None, channels=None, label=None):
    """Put slots that failed to transcribe back in the queue.

    Returns (job_id, queued, problems).

    create_job cannot do this. It starts from a channels x dates request and
    asks the recorder which hours exist — the round trip that makes an
    operator pick a date range in the first place. A retry needs none of it:
    the rows are already in `slots`, each carries its own air time, basename
    and language, and which ones failed is a fact the database holds. So this
    reads the failures and resets them in place.

    Scope is a filter over status='error', never a list of ids to trust
    blindly: `slot_ids` and `channels` narrow it, and with neither the whole
    backlog goes. A slot that has since succeeded is therefore skipped rather
    than re-run.

    Each slot's own language is kept. A retry that quietly re-transcribed a
    Gujarati channel as Hindi because the request carried one language field
    would be worse than the failure it is fixing.
    """
    where, params = ["status = 'error'"], []
    if slot_ids:
        where.append("id = ANY(%s)")
        params.append([int(i) for i in slot_ids])
    if channels:
        where.append("channel_slug = ANY(%s)")
        params.append(list(channels))
    rows = db.query(f"""SELECT id, channel_slug, date, air_time, language
                          FROM slots WHERE {' AND '.join(where)}
                         ORDER BY air_time""", params)
    if not rows:
        return None, 0, ["nothing is failed in that scope"]

    langs = sorted({r["language"] or "" for r in rows})
    slugs = sorted({r["channel_slug"] for r in rows})
    dates = sorted({r["date"] for r in rows})
    job_id, now = str(uuid.uuid4()), db.now_iso()
    # The shape the Overview and Queue cards read: they count spec.channels and
    # spec.dates to describe a job, and a retry has both.
    spec = {"channels": slugs, "dates": dates, "hours": None,
            "mode": "retry_failed", "slots": len(rows)}

    con = db.get_con()
    try:
        con.execute(
            """INSERT INTO queue_jobs
                 (job_id, label, language, spec, total_slots, skipped,
                  status, created_at)
               VALUES (%s,%s,%s,%s,%s,0,'queued',%s)""",
            (job_id, label or _retry_label(slugs, dates),
             langs[0] if len(langs) == 1 else "mixed",
             json.dumps(spec), len(rows), now))
        con.commit()

        for r in rows:
            # A slot can fail after some of its segments are already in — the
            # ingest error path marks the row, it does not roll the inserts
            # back — so the transcript is cleared before the retry, exactly as
            # a redo job does. Usually deletes nothing.
            db.purge_slot_segments(con, r["id"])
            con.execute(
                """UPDATE slots
                     SET status='pending', attempts=0, error_msg=NULL,
                         priority=%s, updated_at=%s, started_at=NULL,
                         finished_at=NULL, proc_sec=NULL
                   WHERE id=%s AND status='error'""",
                (JOB_PRIORITY, now, r["id"]))
            con.execute(
                "INSERT INTO job_slots (job_id, slot_id, added_at) "
                "VALUES (%s,%s,%s) ON CONFLICT DO NOTHING",
                (job_id, r["id"], now))
            con.commit()      # short write transactions, as create_job does
    finally:
        con.close()
    return job_id, len(rows), []


def _retry_label(slugs, dates):
    chans = ", ".join(slugs[:3]) + ("…" if len(slugs) > 3 else "")
    span = dates[0] if len(dates) == 1 else f"{min(dates)}..{max(dates)}"
    return f"retry failed · {chans} {span}"


def _default_label(channels, dates, hours):
    chans = ", ".join(channels[:3]) + ("…" if len(channels) > 3 else "")
    span = dates[0] if len(dates) == 1 else f"{min(dates)}..{max(dates)}"
    hrs = f" {len(hours)}h" if hours else ""
    return f"{chans} {span}{hrs}"


def job_progress(job_id):
    """A job plus its live counts, timings and ETA, or None if unknown."""
    job = db.query("SELECT * FROM queue_jobs WHERE job_id=%s", (job_id,), one=True)
    if not job:
        return None
    job["spec"] = _loads(job.get("spec"))
    job.update(_counts(job_id))
    return job


def list_jobs(limit=50):
    jobs = db.query(
        # job_id, not rowid, as the tiebreaker: queue_jobs is keyed by a TEXT
        # job_id, so SQLite's implicit rowid was standing in for insertion
        # order and Postgres has no equivalent. It only decides between jobs
        # created in the SAME second, and job_id is stable on both backends.
        "SELECT * FROM queue_jobs ORDER BY created_at DESC, job_id DESC LIMIT %s",
        (limit,))
    for j in jobs:
        j["spec"] = _loads(j.get("spec"))
        j.update(_counts(j["job_id"]))
    return jobs


def job_slots(job_id):
    """Per-slot detail for a job, newest activity first, with realtime factor."""
    rows = db.query(
        """SELECT s.id, s.channel_slug, s.date, s.basename, s.air_time,
                  s.status, s.attempts, s.error_msg, s.language,
                  s.duration_sec, s.proc_sec, s.fetch_sec, s.n_chunks,
                  s.worker_pid, s.started_at, s.finished_at
           FROM job_slots js JOIN slots s ON s.id = js.slot_id
           WHERE js.job_id = %s
           ORDER BY s.air_time""", (job_id,))
    for r in rows:
        r["rtf"] = (round(r["duration_sec"] / r["proc_sec"], 1)
                    if r["duration_sec"] and r["proc_sec"] else None)
    return rows


def _loads(s):
    try:
        return json.loads(s) if s else None
    except Exception:
        return None


def _counts(job_id):
    """Derive progress from the job's slots. Terminal jobs keep their frozen
    totals so a later job re-running a shared slot can't rewrite history."""
    rows = db.query(
        """SELECT s.status, COUNT(*) c,
                  SUM(COALESCE(s.proc_sec, 0))     proc,
                  SUM(COALESCE(s.duration_sec, 0)) audio
           FROM job_slots js JOIN slots s ON s.id = js.slot_id
           WHERE js.job_id = %s GROUP BY s.status""", (job_id,))
    by_status = {r["status"]: r["c"] for r in rows}
    total = sum(by_status.values())
    done = by_status.get("done", 0)
    return {
        "by_status": by_status,
        "counted_slots": total,
        "done_slots": done,
        "pending_slots": by_status.get("pending", 0),
        "processing_slots": by_status.get("processing", 0),
        "error_slots": by_status.get("error", 0),
        "cancelled_slots": by_status.get("cancelled", 0),
        "percent": round(100.0 * done / total, 1) if total else 0.0,
        "proc_sec_total": round(sum(r["proc"] or 0 for r in rows), 1),
        "audio_sec_total": round(sum(r["audio"] or 0 for r in rows), 1),
    }


def refresh_job_status(job_id):
    """Advance a job's lifecycle from its slots. Called after each slot
    finishes; freezes totals and stamps wall time the moment nothing is left
    outstanding, which is what makes 'time at the end' a real number rather
    than a running sum."""
    job = db.query("SELECT * FROM queue_jobs WHERE job_id=%s", (job_id,), one=True)
    if not job or job["status"] in ("completed", "cancelled"):
        return
    c = _counts(job_id)
    outstanding = c["pending_slots"] + c["processing_slots"]
    con = db.get_con()
    try:
        if job["status"] == "queued" and outstanding < c["counted_slots"]:
            con.execute(
                "UPDATE queue_jobs SET status='running', started_at=COALESCE(started_at,%s) "
                "WHERE job_id=%s", (db.now_iso(), job_id))
        if outstanding == 0:
            row = con.execute(
                """SELECT MIN(s.started_at) a, MAX(s.finished_at) b
                   FROM job_slots js JOIN slots s ON s.id = js.slot_id
                   WHERE js.job_id=%s""", (job_id,)).fetchone()
            wall = _wall_seconds(row["a"], row["b"])
            status = "error" if c["error_slots"] and not c["done_slots"] else "completed"
            con.execute(
                """UPDATE queue_jobs
                     SET status=%s, finished_at=%s, proc_sec=%s, audio_sec=%s,
                         wall_sec=%s, started_at=COALESCE(started_at, %s)
                   WHERE job_id=%s""",
                (status, db.now_iso(), c["proc_sec_total"], c["audio_sec_total"],
                 wall, row["a"], job_id))
        con.commit()
    finally:
        con.close()


def _wall_seconds(a, b):
    try:
        fmt = "%Y-%m-%d %H:%M:%S"
        return round((datetime.strptime(b, fmt) - datetime.strptime(a, fmt))
                     .total_seconds(), 1)
    except Exception:
        return None


def cancel_job(job_id):
    """Stop a job. Slots it still owns exclusively go back out of the queue;
    in-flight ones are asked to stop cooperatively — workers check this list
    once per decode batch. Slots another active job also wants are left alone.
    """
    job = db.query("SELECT * FROM queue_jobs WHERE job_id=%s", (job_id,), one=True)
    if not job:
        return None
    rows = db.query(
        """SELECT s.id, s.status FROM job_slots js JOIN slots s ON s.id = js.slot_id
           WHERE js.job_id=%s""", (job_id,))
    stopped = signalled = 0
    con = db.get_con()
    try:
        for r in rows:
            shared = con.execute(
                """SELECT 1 FROM job_slots js JOIN queue_jobs j ON j.job_id = js.job_id
                   WHERE js.slot_id=%s AND js.job_id<>%s
                     AND j.status IN ('queued','running') LIMIT 1""",
                (r["id"], job_id)).fetchone()
            if shared:
                continue
            if r["status"] == "pending":
                con.execute("UPDATE slots SET status='cancelled', updated_at=%s WHERE id=%s",
                            (db.now_iso(), r["id"]))
                stopped += 1
            elif r["status"] == "processing":
                ingest.request_cancel(r["id"])
                signalled += 1
        con.execute(
            "UPDATE queue_jobs SET status='cancelled', finished_at=%s WHERE job_id=%s",
            (db.now_iso(), job_id))
        con.commit()
    finally:
        con.close()
    return {"job_id": job_id, "cancelled_pending": stopped,
            "signalled_in_flight": signalled}


def delete_job(job_id):
    """Forget a finished job. Returns (result, error).

    Only the job's own bookkeeping goes — the row and its job_slots
    membership. The slots and everything transcribed from them stay: a job
    does not own its work (see the module docstring), it merely asked for it,
    and continuous ingest or another job may hold the same slots. Deleting the
    request must never delete the archive.

    job_slots is cleared explicitly rather than left to ON DELETE CASCADE, so
    the intent is readable here and does not depend on the pragma.
    """
    job = db.query("SELECT status FROM queue_jobs WHERE job_id=%s",
                   (job_id,), one=True)
    if not job:
        return None, "not found"
    if job["status"] in ("queued", "running"):
        return None, f"job is {job['status']} — cancel it before deleting"
    con = db.get_con()
    try:
        n = con.execute("DELETE FROM job_slots WHERE job_id=%s", (job_id,)).rowcount
        con.execute("DELETE FROM queue_jobs WHERE job_id=%s", (job_id,))
        con.commit()
    finally:
        con.close()
    return {"job_id": job_id, "slots_unlinked": n}, None
