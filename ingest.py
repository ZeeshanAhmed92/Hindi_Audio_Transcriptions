"""Continuous ingest: discover finalized recorder slots and feed them through
the shared GPU worker pool.

Two daemon threads (started from app.main):
  - discovery loop: recorder sources -> channel_config sync; enabled channels'
    recent slots -> `slots` rows (status=pending).
  - dispatch loop: pending slots -> download audio (.wav sidecar preferred,
    .ts fallback) -> worker_pool.apply_async(run_slot_task) -> on result store
    segments + FTS, run the keyword matcher.
"""
import functools
import os
import queue
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta

import db
import governor
import matcher
import recorder_client as rec
import wordbank
from recorder_client import RecorderUnavailable

POLL_SEC = int(os.environ.get("INGEST_POLL_SEC", "30"))
BACKFILL_DAYS = int(os.environ.get("INGEST_BACKFILL_DAYS", "2"))
MAX_ATTEMPTS = int(os.environ.get("INGEST_MAX_ATTEMPTS", "3"))
# Manual hard ceiling on concurrent slots. 0 (the default) means "no manual
# cap" — the governor sizes concurrency from the pool and live resource
# pressure. Set it only to force a specific limit; it can lower the governor's
# target but never raise it.
MAX_INFLIGHT = int(os.environ.get("INGEST_MAX_INFLIGHT", "0"))
# Correction + matching happen on these threads instead of the pool's single
# result-handler thread. 2 is enough to stay ahead of the GPU; the bound keeps
# a stalled downstream service from growing an unbounded backlog.
POST_THREADS   = int(os.environ.get("ASR_POST_THREADS", "2"))
POST_QUEUE_MAX = int(os.environ.get("ASR_POST_QUEUE", "64"))
# Slot downloads (~115 MB each) run here so they overlap with GPU work instead
# of blocking the dispatcher.
FETCH_THREADS  = int(os.environ.get("ASR_FETCH_THREADS", "2"))
# Spool files older than this with no slot still using them get reaped.
SPOOL_TTL_SEC  = int(os.environ.get("ASR_SPOOL_TTL_SEC", "7200"))

# English and Indic decoding side by side (see _lane). Only safe when their two
# services run on different cards, so "auto" turns it on exactly when .env pins
# them apart (ENGLISH_ASR_GPU / INDIC_ASR_GPU, applied by run_all.sh). 1/0 force.
def _parallel_lanes_setting():
    v = os.environ.get("INGEST_PARALLEL_LANES", "auto").strip().lower()
    if v in ("1", "true", "yes", "on"):
        return True
    if v in ("0", "false", "no", "off"):
        return False
    en = os.environ.get("ENGLISH_ASR_GPU", "").strip()
    ind = os.environ.get("INDIC_ASR_GPU", "").strip()
    return bool(en and ind and en != ind)


PARALLEL_LANES = _parallel_lanes_setting()
# English's share of the in-flight budget when the lanes run side by side: its
# service decodes one file at a time, so 2 = one decoding + the next download.
ENGLISH_INFLIGHT = int(os.environ.get("INGEST_ENGLISH_INFLIGHT", "2"))

SPOOL_DIR = os.path.join(
    os.environ.get("TRANSCRIPTION_BASE_PATH", "./transcription_data"), "ingest")

_pool = None            # the shared mp worker pool (set by start())
_run_slot_task = None   # worker fn (picklable, lives in app.py)
_cancel_list = None     # Manager().list() shared with workers (set by start())
_inflight = 0
_inflight_lock = threading.Lock()
_recorder_down = False  # log unreachable only on state change
_post_q = queue.Queue(maxsize=POST_QUEUE_MAX)
_inflight_lane = None   # lane currently in flight (see _lane, _dispatch_once)
_language_affinity = True  # lane = language; start() turns it off under indic
_parallel = False       # lanes side by side (start(): PARALLEL_LANES under indic)
_inflight_by_lane = {}  # lane -> slots in flight, parallel lanes only
_slot_lane = {}         # slot id -> the lane it was counted against
# Recorder download health, tracked separately from the discovery API's health:
# the two can diverge, and this is the one that starves the GPU.
_fetch_down_since = None
_fetch_last_error = None
_fetch_fail_count = 0
_fetch_backoff_until = 0.0
_fetch_state_lock = threading.Lock()
_fetch_pool = ThreadPoolExecutor(max_workers=FETCH_THREADS,
                                 thread_name_prefix="ingest-fetch")


def _log(msg):
    print(f"[ingest {datetime.now():%H:%M:%S}] {msg}", flush=True)


def inflight() -> int:
    """Slots currently submitted to the pool. Read-only accessor for the
    dashboard/governor so nothing else touches the counter directly."""
    with _inflight_lock:
        return _inflight


def target_inflight() -> int:
    """How many slots we're currently willing to have in flight.

    The governor decides this from pool size and live resource pressure.
    INGEST_MAX_INFLIGHT, if set, still applies as a hard manual ceiling so the
    old knob keeps working for anyone who relies on it.
    """
    t = governor.target_inflight()
    return min(t, MAX_INFLIGHT) if MAX_INFLIGHT else t


def _release_inflight(slot_id=None):
    """Give back one in-flight slot. Clearing the lane when the pool drains
    is what lets the dispatcher switch to a different lane."""
    global _inflight, _inflight_lane
    with _inflight_lock:
        _inflight -= 1
        lane = _slot_lane.pop(slot_id, None)
        if lane is not None:
            _inflight_by_lane[lane] = max(0, _inflight_by_lane.get(lane, 0) - 1)
        if _inflight <= 0:
            _inflight = max(_inflight, 0)
            _inflight_lane = None


def request_cancel(slot_id):
    """Ask whichever worker holds this slot to stop. Cooperative: the decode
    loop checks this shared list once per batch and returns what it has."""
    if _cancel_list is not None:
        _cancel_list.append(f"slot-{slot_id}")


def _refresh_jobs_for_slot(slot_id):
    """Advance any queue jobs this slot belongs to. Imported lazily because
    queue_jobs imports this module (for upsert_slot / request_cancel), and a
    top-level import here would be circular."""
    try:
        import queue_jobs
        for r in db.query("SELECT job_id FROM job_slots WHERE slot_id=%s", (slot_id,)):
            queue_jobs.refresh_job_status(r["job_id"])
    except Exception:
        _log("job status refresh failed:\n" + traceback.format_exc())


def post_backlog() -> int:
    """Slots waiting on word bank + matching. A number that climbs and stays
    high means post-processing is the bottleneck, not the GPU."""
    return _post_q.qsize()


def _hms(sec):
    return f"{sec // 3600:02d}:{(sec % 3600) // 60:02d}:{sec % 60:02d}"


def _basename_for(slot_start_sec: int) -> str:
    """Mirror the recorder's slot naming: HHMM for minute-aligned slots,
    HHMMSS otherwise."""
    h, rem = divmod(slot_start_sec, 3600)
    m, s = divmod(rem, 60)
    return f"{h:02d}{m:02d}" if s == 0 else f"{h:02d}{m:02d}{s:02d}"


# =============================================================
# Discovery
# =============================================================

def _sync_channels(sources):
    con = db.get_con()
    try:
        for s in sources:
            con.execute(
                """INSERT INTO channel_config (slug, name, recorder_id, updated_at)
                   VALUES (%s,%s,%s,%s)
                   ON CONFLICT(slug) DO UPDATE SET
                     name = excluded.name, recorder_id = excluded.recorder_id""",
                (s["record_folder_name"], s["name"], s["id"], db.now_iso()))
        con.commit()
    finally:
        con.close()


def upsert_slot(con, channel_slug, date_ymd, basename, air_time, language,
                source_ref=None, duration_sec=None, priority=0):
    """Register one recorder slot as queue work. Shared by continuous
    discovery and by queue jobs so both produce identical rows.

    INSERT OR IGNORE against UNIQUE(channel_slug, date, basename) is the
    idempotency gate: re-discovering an hour, or a job asking for one ingest
    already has, attaches to the existing row instead of duplicating it.
    Returns the slot id either way.
    """
    con.execute(
        """INSERT INTO slots
             (channel_slug, date, basename, air_time, language,
              status, source_ref, duration_sec, updated_at, priority)
           VALUES (%s,%s,%s,%s,%s, 'pending', %s,%s,%s,%s)
               ON CONFLICT DO NOTHING""",
        (channel_slug, date_ymd, basename, air_time, language,
         source_ref or f"{channel_slug}/{date_ymd}/{basename}.ts",
         duration_sec, db.now_iso(), priority))
    row = con.execute(
        "SELECT id FROM slots WHERE channel_slug=%s AND date=%s AND basename=%s",
        (channel_slug, date_ymd, basename)).fetchone()
    return row["id"] if row else None


def _discover_once():
    global _recorder_down
    try:
        sources = rec.list_sources()
    except RecorderUnavailable as e:
        if not _recorder_down:
            _log(f"recorder unreachable ({e}); will keep retrying")
            _recorder_down = True
        return
    if _recorder_down:
        _log("recorder reachable again")
        _recorder_down = False
    _sync_channels(sources)

    enabled = db.query("SELECT * FROM channel_config WHERE enabled=1")
    if not enabled:
        return
    today = datetime.now().date()
    dates = [(today - timedelta(days=i)) for i in range(BACKFILL_DAYS)]

    con = db.get_con()
    try:
        for ch in enabled:
            for d in dates:
                date_dash = d.strftime("%Y-%m-%d")
                ymd = d.strftime("%Y%m%d")
                try:
                    slots = rec.recording_slots(ch["slug"], date_dash)
                except RecorderUnavailable:
                    return
                for s in slots:
                    if not s.get("has_file") or s.get("in_progress") or s.get("is_live"):
                        continue
                    basename = _basename_for(s["slot_start_sec"])
                    upsert_slot(
                        con, ch["slug"], ymd, basename,
                        f"{date_dash} {_hms(s['slot_start_sec'])}",
                        ch["language"], duration_sec=s.get("duration_sec"),
                        priority=0)
        con.commit()
    finally:
        con.close()


def _discovery_loop():
    while True:
        try:
            _discover_once()
        except Exception:
            _log("discovery error:\n" + traceback.format_exc())
        time.sleep(POLL_SEC)


# =============================================================
# Dispatch
# =============================================================

def _mark(slot_id, status, error_msg=None, bump_attempts=False):
    db.execute(
        f"""UPDATE slots SET status=%s, error_msg=%s,
              attempts = attempts + {1 if bump_attempts else 0}, updated_at=%s
            WHERE id=%s""",
        (status, error_msg, db.now_iso(), slot_id))


def _fmt_dur(sec):
    """Human elapsed: 47.2s / 2m 51s / 1h 08m."""
    if sec is None:
        return "?"
    sec = float(sec)
    if sec < 60:
        return f"{sec:.1f}s"
    m, s = divmod(int(round(sec)), 60)
    if m < 60:
        return f"{m}m {s:02d}s"
    h, m = divmod(m, 60)
    return f"{h}h {m:02d}m"


def _fetch_audio(slot):
    """Download the slot's audio to the spool. Prefer the 16k mono .wav
    sidecar (skips preprocessing); fall back to the .ts.
    Returns (local_path, is_wav) or (None, None) when neither exists."""
    base_rel = f"{slot['channel_slug']}/{slot['date']}/{slot['basename']}"
    dest_dir = os.path.join(SPOOL_DIR, slot["channel_slug"], slot["date"])
    wav_dest = os.path.join(dest_dir, f"{slot['basename']}.wav")
    if rec.download(f"{base_rel}.wav", wav_dest):
        return wav_dest, True
    ts_dest = os.path.join(dest_dir, f"{slot['basename']}.ts")
    if rec.download(f"{base_rel}.ts", ts_dest):
        return ts_dest, False
    return None, None


# How often segments_vocab is rebuilt. It is the term list search consults to
# decide, in one indexed query, which of a term's 156-1,273 candidate spellings
# the corpus actually has; asking `segments` per spelling costs 240 ms apiece
# for the ones that are absent, which is most of them.
#
# The interval is a straight trade. Everything above the matview's watermark is
# checked live by ts_stat over that range, so a longer interval never loses a
# result — it just makes that live range, and so the search, gradually slower.
# The refresh itself is a full ts_stat over the corpus (~14 s at 500k segments)
# and runs CONCURRENTLY, so it costs CPU rather than availability.
VOCAB_REFRESH_SEC = float(os.environ.get("VOCAB_REFRESH_SEC", "600"))
_last_vocab_refresh = 0.0
_vocab_lock = threading.Lock()


def _maybe_refresh_vocab():
    """Rebuild segments_vocab if it has been long enough. Never fatal."""
    global _last_vocab_refresh
    if not _vocab_lock.acquire(blocking=False):
        return                     # one is already running
    try:
        now = time.time()
        if now - _last_vocab_refresh < VOCAB_REFRESH_SEC:
            return
        _last_vocab_refresh = now
        t0 = time.time()
        high = db.refresh_vocab()
        _log(f"segments_vocab refreshed to segment {high} in {time.time()-t0:.1f}s")
    except Exception:
        # A stale vocabulary costs search speed, never correctness — the live
        # tail check covers whatever the matview has not seen.
        _log("vocab refresh error:\n" + traceback.format_exc())
    finally:
        _vocab_lock.release()


def _vocab_loop():
    """Refresh segments_vocab on a clock, whenever segments arrived since the last
    one. It used to run only after a slot's post-processing, so the slots that
    finish after ~:13 each hour waited ~45 min for the next hour's first slot
    (1,464 segments at 12:13 on 2026-09-24) -- and the ~100 s refresh sat inside
    the post-processing thread, holding up alert matching for the next slot."""
    while True:
        time.sleep(60)
        try:
            row = db.query("SELECT (SELECT COALESCE(MAX(id), 0) FROM segments) AS top, "
                           "(SELECT max_segment_id FROM vocab_state) AS seen", one=True)
            if row and row["top"] > (row["seen"] or 0):
                _maybe_refresh_vocab()
        except Exception:
            _log("vocab loop error:\n" + traceback.format_exc())


def _post_worker():
    """Drain the post-processing queue: word bank, matching.

    These run here, off the pool's callback thread, because both are slow.
    multiprocessing.Pool delivers every result through a SINGLE handler
    thread, so doing that work inline stalled delivery of every other
    worker's result and froze the in-flight counter with it.
    """
    while True:
        item = _post_q.get()
        try:
            slot_id, inserted, language = item
            # Word bank BEFORE the matcher, so alerts see whatever it
            # corrects. It corrects nothing unless WORDBANK_AUTO_INGEST=1 —
            # off by default, so a new transcript keeps the words the ASR
            # emitted and the matcher reads those. Its own try/except either
            # way: an empty or broken word bank must never cost a slot its
            # alerts.
            try:
                fixed = wordbank.apply_to_segments(inserted, language)
                if fixed:
                    _log(f"slot {slot_id}: word bank corrected {fixed} word(s)")
            except Exception:
                _log("word bank error:\n" + traceback.format_exc())
            try:
                created = matcher.match_slot(slot_id)
                if created:
                    _log(f"slot {slot_id}: {created} alert(s) created")
            except Exception:
                _log("matcher error:\n" + traceback.format_exc())
        except Exception:
            _log("post-processing error:\n" + traceback.format_exc())
        finally:
            _post_q.task_done()


def _queue_post(slot_id, inserted, language):
    """Hand a finished slot to the post-processing threads. Never blocks: if
    the backlog is full we log and skip, because stalling here would reproduce
    exactly the pool-wide stall this queue exists to prevent. Segments are
    already committed at this point — only the word bank and alerts are
    skipped, and the matcher can be re-run for the slot later."""
    try:
        _post_q.put_nowait((slot_id, inserted, language))
    except queue.Full:
        _log(f"slot {slot_id}: post-processing backlog full "
             f"({POST_QUEUE_MAX}); skipped word bank + matching")


def _on_result(res):
    """Pool callback: persist a finished slot's segments and release its
    in-flight budget. Deliberately does no network or heavy CPU work — see
    _post_worker."""
    global _inflight
    slot_id = res.get("slot_id")
    try:
        if res.get("status") == "success":
            segments = res.get("segments") or []
            inserted = []  # (segment_id, text) in insertion order
            language = None
            con = db.get_con()
            try:
                row = con.execute(
                    "SELECT language, channel_slug, date, basename "
                    "FROM slots WHERE id=%s", (slot_id,)).fetchone()
                language = row["language"] if row else None
                label = (f"{row['channel_slug']}/{row['date']}/{row['basename']}"
                         if row else f"slot-{slot_id}")
                for i, seg in enumerate(segments):
                    text = (seg.get("text") or "").strip()
                    if not text:
                        continue
                    cur = con.execute(
                        """INSERT INTO segments (slot_id, seg_index, start_sec, end_sec, text)
                           VALUES (%s,%s,%s,%s,%s)""",
                        (slot_id, i, seg["start"], seg["end"], text))
                    # No separate index write: segments.tsv is a GENERATED
                    # column, so the row IS the index entry.
                    inserted.append((cur.lastrowid, text))
                con.execute(
                    """UPDATE slots SET status='done', error_msg=NULL,
                         updated_at=%s, finished_at=%s, proc_sec=%s, worker_pid=%s,
                         n_chunks=%s, duration_sec=COALESCE(%s, duration_sec)
                       WHERE id=%s""",
                    (db.now_iso(), db.now_iso(), res.get("proc_sec"),
                     res.get("worker_pid"), res.get("n_chunks"),
                     res.get("audio_sec"), slot_id))
                con.commit()
            finally:
                con.close()
            # Correction + matching are deferred to the post-processing
            # threads; segments are already committed above, so they survive
            # regardless of what happens downstream.
            _queue_post(slot_id, inserted, language)
            proc_sec  = res.get("proc_sec")
            audio_sec = res.get("audio_sec")
            rtf = (f"{audio_sec / proc_sec:.1f}x realtime"
                   if audio_sec and proc_sec else "rtf n/a")
            _log(f"slot {slot_id} {label}: done in {_fmt_dur(proc_sec)} — "
                 f"{audio_sec or 0:.0f}s audio, {rtf}, "
                 f"{res.get('n_chunks') or 0} chunks, {len(segments)} segments, "
                 f"worker {res.get('worker_pid')}")
        else:
            _retry_or_fail(slot_id, res.get("message"))
            _log(f"slot {slot_id}: worker error after {_fmt_dur(res.get('proc_sec'))}: "
                 f"{(res.get('message') or '')[:300]}")
        _refresh_jobs_for_slot(slot_id)
    except Exception:
        _log("result handling error:\n" + traceback.format_exc())
    finally:
        for p in (res.get("local_path"), res.get("wav_path")):
            if p and os.path.exists(p):
                try:
                    os.remove(p)
                except OSError:
                    pass
        _release_inflight(slot_id)


# Failures worth another go rather than burning the slot. GPU OOM is the one
# that matters: any concurrency policy that pushes VRAM toward its ceiling will
# occasionally hit it, and marking those terminal silently loses transcripts.
_RETRYABLE_MARKERS = (
    "CUDA out of memory",
    "OutOfMemoryError",
    "CUDA error: out of memory",
    "RecorderUnavailable",
    "cuDNN error",
)


def _trim_error(msg, limit=2000):
    """Keep the END of a traceback, not the start.

    The line that says what went wrong is the last one — the log line below
    already reads it that way. Truncating from the head stored a few dozen
    frames of urllib3 on the way in and dropped the ConnectionError that named
    the cause, which is the line the dashboard shows beside a failed hour.
    """
    msg = (msg or "").strip()
    return msg if len(msg) <= limit else "…" + msg[-(limit - 1):]


def _retry_or_fail(slot_id, message, what="worker failed"):
    """Send a failed slot back to pending when the cause looks transient and
    it still has attempts left; otherwise mark it terminally errored."""
    msg = message or what
    retryable = any(m in msg for m in _RETRYABLE_MARKERS)
    row = db.query("SELECT attempts FROM slots WHERE id=%s", (slot_id,), one=True)
    attempt = ((row or {}).get("attempts") or 0) + 1
    if retryable and attempt < MAX_ATTEMPTS:
        _mark(slot_id, "pending", _trim_error(msg, 500), bump_attempts=True)
        _log(f"slot {slot_id}: transient failure (attempt {attempt}/{MAX_ATTEMPTS}), "
             f"requeued: {msg.strip().splitlines()[-1][:200]}")
    else:
        _mark(slot_id, "error", _trim_error(msg), bump_attempts=True)


def _on_error(slot_id, exc):
    """Pool error callback. Bound to its slot with functools.partial: without
    the id a task that dies without returning leaves its slot stuck in
    'processing' until the next process restart."""
    _log(f"slot {slot_id}: pool task raised: {exc}")
    try:
        _retry_or_fail(slot_id, f"{type(exc).__name__}: {exc}", "pool task raised")
        _refresh_jobs_for_slot(slot_id)
    except Exception:
        _log("error-callback handling failed:\n" + traceback.format_exc())
    finally:
        _release_inflight(slot_id)


def _lane(language):
    """Slots in the same lane may be in flight together.

    With a model in every worker (ASR_ENGINE=nemo) the lane is the language:
    a worker switching language unloads and reloads a 523 MB checkpoint.
    Under ASR_ENGINE=indic the workers hold nothing and the lane is the
    SERVICE. Every non-English language queues on :5007's one multilingual
    checkpoint (`lang` is a per-request prompt token), so they mix freely.
    English (:5006) must not decode beside them: it grows 2570 -> 3352 MiB for
    its whole decode, and with an Indic peak (5930) plus translate/translit
    (2972) that is ~12.4 GB on the 12 GB card (measured 2026-10-07).
    With a second card holding the Indic ASR alone, that limit is gone: the
    two lanes then run side by side, each with its own budget (_dispatch_parallel).
    """
    if _language_affinity:
        return language
    return "english" if language == "english" else "indic"


def _claim(slot, lane):
    """Claim the slot before handing it to a fetch thread so the next tick
    can't pick it up again, and count it against the budget immediately — a
    slot being downloaded is a slot on its way to the GPU."""
    global _inflight, _inflight_lane
    _mark(slot["id"], "fetching")
    with _inflight_lock:
        _inflight += 1
        _inflight_lane = lane
        if _parallel:
            _inflight_by_lane[lane] = _inflight_by_lane.get(lane, 0) + 1
            _slot_lane[slot["id"]] = lane
    _fetch_pool.submit(_fetch_and_submit, dict(slot))


def _lane_caps():
    """In-flight ceiling per lane when the lanes run side by side: English its
    small allowance, Indic the rest of the governor's target. The two add up to
    the target, so the pool (sized to it) never queues an English slot behind
    Indic ones. Under resource pressure (target 1) each lane still keeps one."""
    target = target_inflight()
    en = max(1, min(ENGLISH_INFLIGHT, target - 1))
    return {"english": en, "indic": max(1, target - en)}


def _dispatch_parallel():
    """Each lane takes its own oldest work, up to its own cap. No lane drains
    for the other: English and Indic decode on different cards."""
    caps = _lane_caps()
    for lane, where in (("indic", "language <> 'english'"),
                        ("english", "language = 'english'")):
        with _inflight_lock:
            budget = caps[lane] - _inflight_by_lane.get(lane, 0)
        if budget <= 0:
            continue
        pending = db.query(
            f"""SELECT * FROM slots WHERE status='pending' AND {where}
                ORDER BY priority DESC, air_time LIMIT %s""", [budget])
        for slot in pending:
            _claim(slot, lane)


def _dispatch_once():
    global _inflight, _inflight_lane
    # While downloads are failing, don't re-claim every pending slot on every
    # tick — that just churns rows between fetching and pending. One probe per
    # backoff window is enough to notice the recorder coming back.
    with _fetch_state_lock:
        if _fetch_backoff_until and time.time() < _fetch_backoff_until:
            return
    if _parallel:
        return _dispatch_parallel()
    with _inflight_lock:
        budget = target_inflight() - _inflight
        lane_now = _inflight_lane if _inflight > 0 else None
    if budget <= 0:
        return
    # Lane affinity (see _lane). Per-language models: mp.Pool gives no control
    # over which worker takes a task, so an interleaved queue would make almost
    # every worker reload on almost every task — while anything is in flight we
    # only dispatch that same language, skipping ahead of older slots in others.
    # Service lanes must NOT skip ahead: with the queue behind, the Indic lane
    # always has more work and English would never get a turn. There the oldest
    # slot decides; if it is in the other lane, the current one drains first.
    # Ordering by priority puts explicitly requested work ahead of the rolling
    # backfill. Within one air hour every slot ties on air_time, and English
    # last makes the service lanes switch about twice an hour, not every slot.
    params = [budget]
    lane_clause = ""
    if _language_affinity and lane_now is not None:
        lane_clause = "AND language = %s"
        params = [lane_now, budget]
    pending = db.query(
        f"""SELECT * FROM slots WHERE status='pending' {lane_clause}
            ORDER BY priority DESC, air_time,
                     CASE WHEN language = 'english' THEN 1 ELSE 0 END
            LIMIT %s""", params)
    if not pending:
        return  # with a lane clause: other languages wait until this drains
    lane = _lane(pending[0]["language"])
    if lane_now is not None and lane != lane_now:
        return  # the oldest work is in the other lane: let this one drain
    for slot in pending:
        # With nothing in flight the pick above is unfiltered and can span
        # lanes; claim only the leading run in the first slot's lane.
        if _lane(slot["language"]) != lane:
            break
        _claim(slot, lane)


FETCH_BACKOFF_SEC = int(os.environ.get("ASR_FETCH_BACKOFF_SEC", "30"))


def _note_fetch_failure(exc):
    """Record a failed slot download and back the dispatcher off.

    Without the backoff the loop re-claims every pending slot every 5 s while
    the recorder is down, churning the DB (fetching -> pending, hundreds of
    rows) for nothing. Logging is state-change-based so a long outage costs a
    couple of lines, not one per slot per tick.
    """
    global _fetch_down_since, _fetch_last_error, _fetch_fail_count, _fetch_backoff_until
    with _fetch_state_lock:
        first = _fetch_down_since is None
        if first:
            _fetch_down_since = time.time()
            _fetch_fail_count = 0
        _fetch_fail_count += 1
        _fetch_last_error = str(exc)[:300]
        _fetch_backoff_until = time.time() + FETCH_BACKOFF_SEC
        n = _fetch_fail_count
    if first:
        _log(f"recorder downloads failing — queue is stalled, slots stay pending "
             f"and keep their retries. Backing off {FETCH_BACKOFF_SEC}s between "
             f"attempts. Cause: {exc}")
    elif n % 20 == 0:
        down_for = _fmt_dur(time.time() - _fetch_down_since)
        _log(f"recorder downloads still failing after {down_for} ({n} attempts)")


def _note_fetch_success():
    global _fetch_down_since, _fetch_last_error, _fetch_fail_count, _fetch_backoff_until
    with _fetch_state_lock:
        if _fetch_down_since is None:
            return
        down_for = _fmt_dur(time.time() - _fetch_down_since)
        n = _fetch_fail_count
        _fetch_down_since = None
        _fetch_last_error = None
        _fetch_fail_count = 0
        _fetch_backoff_until = 0.0
    _log(f"recorder downloads recovered after {down_for} ({n} failed attempts)")


def recorder_fetch_status():
    """Whether slot downloads are working — what the queue page shows when
    nothing is progressing."""
    with _fetch_state_lock:
        if _fetch_down_since is None:
            return {"ok": True}
        return {
            "ok": False,
            "down_for_sec": round(time.time() - _fetch_down_since, 1),
            "failed_attempts": _fetch_fail_count,
            "last_error": _fetch_last_error,
        }


def _fetch_and_submit(slot):
    """Download one slot and hand it to the worker pool. Runs on a fetch
    thread: a slot is ~115 MB, and doing this inline on the dispatch thread
    serialised GPU feeding behind the network."""
    _fetch_t0 = time.perf_counter()
    try:
        local_path, is_wav = _fetch_audio(slot)
    except RecorderUnavailable as e:
        # The slot goes straight back to pending WITHOUT bumping attempts —
        # the recorder being down is not the slot's fault and must not burn
        # its retry budget. Log on the way into the failing state (and count
        # the rest) so a starved queue is never silent: without this the UI
        # shows "running, nothing in flight, no throttle reason", which is
        # indistinguishable from a hang.
        _note_fetch_failure(e)
        _mark(slot["id"], "pending", f"recorder unavailable: {e}")
        _release_inflight(slot["id"])
        return
    except Exception:
        _log("fetch error:\n" + traceback.format_exc())
        _retry_or_fail(slot["id"], traceback.format_exc(), "fetch failed")
        _release_inflight(slot["id"])
        return
    fetch_sec = round(time.perf_counter() - _fetch_t0, 3)
    _note_fetch_success()

    if local_path is None:
        if slot["attempts"] + 1 >= MAX_ATTEMPTS:
            _mark(slot["id"], "error", "audio not available on recorder",
                  bump_attempts=True)
            _log(f"slot {slot['id']} ({slot['source_ref']}): giving up, no file")
        else:
            _mark(slot["id"], "pending", "audio not yet available",
                  bump_attempts=True)
        _release_inflight(slot["id"])
        return

    db.execute(
        """UPDATE slots SET status='processing', error_msg=NULL,
             updated_at=%s, started_at=%s, finished_at=NULL,
             proc_sec=NULL, fetch_sec=%s
           WHERE id=%s""",
        (db.now_iso(), db.now_iso(), fetch_sec, slot["id"]))
    task = {"slot_id": slot["id"], "local_path": local_path,
            "is_wav": is_wav, "language": slot["language"]}
    _pool.apply_async(_run_slot_task, (task,),
                      callback=_on_result,
                      error_callback=functools.partial(_on_error, slot["id"]))
    _log(f"slot {slot['id']} ({slot['source_ref']}): submitted "
         f"({'wav' if is_wav else 'ts'}, {slot['language']}, "
         f"fetched in {_fmt_dur(fetch_sec)})")


def _dispatch_loop():
    while True:
        try:
            _dispatch_once()
        except Exception:
            _log("dispatch error:\n" + traceback.format_exc())
        time.sleep(5)


def _reap_spool_once():
    """Delete stale spool files. Normally a slot's audio is removed as soon as
    its result lands, but a crash between download and result leaves a ~115 MB
    orphan behind and nothing else would ever clean it up."""
    if not os.path.isdir(SPOOL_DIR):
        return
    busy = {r["source_ref"] for r in db.query(
        "SELECT source_ref FROM slots WHERE status IN ('fetching','processing')")}
    cutoff = time.time() - SPOOL_TTL_SEC
    freed = 0
    for root, _dirs, files in os.walk(SPOOL_DIR):
        for name in files:
            p = os.path.join(root, name)
            rel = os.path.relpath(p, SPOOL_DIR)
            # source_ref is "<slug>/<date>/<basename>.ts"; the spooled file may
            # be the .wav sidecar, so compare without the extension.
            stem = os.path.splitext(rel)[0]
            if any(os.path.splitext(b or "")[0] == stem for b in busy):
                continue
            try:
                if os.path.getmtime(p) < cutoff:
                    freed += os.path.getsize(p)
                    os.remove(p)
            except OSError:
                pass
    if freed:
        _log(f"spool reaper: freed {freed / (1 << 20):.0f} MiB of stale audio")


def _reaper_loop():
    while True:
        try:
            _reap_spool_once()
        except Exception:
            _log("spool reaper error:\n" + traceback.format_exc())
        time.sleep(max(SPOOL_TTL_SEC // 4, 300))


# =============================================================
# Entry
# =============================================================

def _lanes_label():
    if _language_affinity:
        return "per-language"
    if _parallel:
        c = _lane_caps()
        return f"english+indic side by side (english<={c['english']} indic<={c['indic']})"
    return "english|indic"


def start(worker_pool, run_slot_task, cancel_list=None, language_affinity=True):
    """Called from app.main after the pool exists. language_affinity=False
    when the workers hold no model: lanes are then services (see _lane)."""
    global _pool, _run_slot_task, _cancel_list, _language_affinity, _parallel
    _pool = worker_pool
    _run_slot_task = run_slot_task
    _cancel_list = cancel_list
    _language_affinity = language_affinity
    # Per-language lanes (nemo) are about model reloads in shared workers, not
    # cards — side by side applies to the two service lanes only.
    _parallel = PARALLEL_LANES and not language_affinity

    # Reconcile slots orphaned by a previous crash/restart.
    db.execute("UPDATE slots SET status='pending' "
               "WHERE status IN ('processing', 'fetching')")

    os.makedirs(SPOOL_DIR, exist_ok=True)
    threading.Thread(target=_discovery_loop, daemon=True,
                     name="ingest-discovery").start()
    threading.Thread(target=_dispatch_loop, daemon=True,
                     name="ingest-dispatch").start()
    for i in range(POST_THREADS):
        threading.Thread(target=_post_worker, daemon=True,
                         name=f"ingest-post-{i}").start()
    threading.Thread(target=_reaper_loop, daemon=True,
                     name="ingest-reaper").start()
    threading.Thread(target=_vocab_loop, daemon=True,
                     name="ingest-vocab").start()
    cap = f" cap={MAX_INFLIGHT}" if MAX_INFLIGHT else ""
    _log(f"started (poll={POLL_SEC}s backfill={BACKFILL_DAYS}d "
         f"target={target_inflight()}{cap} fetch_threads={FETCH_THREADS} "
         f"post_threads={POST_THREADS} "
         f"lanes={_lanes_label()} "
         f"recorder={rec.BASE_URL})")
