"""Continuous ingest: discover finalized recorder slots and feed them through
the shared GPU worker pool.

Two daemon threads (started from app.main):
  - discovery loop: recorder sources -> channel_config sync; enabled channels'
    recent slots -> `slots` rows (status=pending).
  - dispatch loop: pending slots -> download audio (.wav sidecar preferred,
    .ts fallback) -> worker_pool.apply_async(run_slot_task) -> on result store
    segments + FTS, run the keyword matcher.
"""
import os
import threading
import time
import traceback
from datetime import datetime, timedelta

import correct
import db
import matcher
import recorder_client as rec
from recorder_client import RecorderUnavailable

POLL_SEC = int(os.environ.get("INGEST_POLL_SEC", "30"))
BACKFILL_DAYS = int(os.environ.get("INGEST_BACKFILL_DAYS", "2"))
MAX_ATTEMPTS = int(os.environ.get("INGEST_MAX_ATTEMPTS", "3"))
MAX_INFLIGHT = int(os.environ.get("INGEST_MAX_INFLIGHT", "2"))

SPOOL_DIR = os.path.join(
    os.environ.get("TRANSCRIPTION_BASE_PATH", "./transcription_data"), "ingest")

_pool = None            # the shared mp worker pool (set by start())
_run_slot_task = None   # worker fn (picklable, lives in app.py)
_inflight = 0
_inflight_lock = threading.Lock()
_recorder_down = False  # log unreachable only on state change


def _log(msg):
    print(f"[ingest {datetime.now():%H:%M:%S}] {msg}", flush=True)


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
                   VALUES (?,?,?,?)
                   ON CONFLICT(slug) DO UPDATE SET
                     name = excluded.name, recorder_id = excluded.recorder_id""",
                (s["record_folder_name"], s["name"], s["id"], db.now_iso()))
        con.commit()
    finally:
        con.close()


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
                    con.execute(
                        """INSERT OR IGNORE INTO slots
                             (channel_slug, date, basename, air_time, language,
                              status, source_ref, duration_sec, updated_at)
                           VALUES (?,?,?,?,?, 'pending', ?,?,?)""",
                        (ch["slug"], ymd, basename,
                         f"{date_dash} {_hms(s['slot_start_sec'])}",
                         ch["language"],
                         f"{ch['slug']}/{ymd}/{basename}.ts",
                         s.get("duration_sec"), db.now_iso()))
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
        f"""UPDATE slots SET status=?, error_msg=?,
              attempts = attempts + {1 if bump_attempts else 0}, updated_at=?
            WHERE id=?""",
        (status, error_msg, db.now_iso(), slot_id))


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


def _apply_corrections(inserted, language):
    """For a slot's just-inserted segments, fetch ByT5-corrected text and
    persist the corrected copy + the per-word correction dictionary. No-op
    unless correction returns a change (so non-Hindi / disabled / service-down
    slots leave corrected_text NULL and match the original only)."""
    if not inserted:
        return
    texts = [t for _, t in inserted]
    corrected = correct.correct_texts(texts, language)
    con = db.get_con()
    try:
        n = 0
        for (seg_id, orig), corr in zip(inserted, corrected):
            if not corr or corr == orig:
                continue
            con.execute("UPDATE segments SET corrected_text=? WHERE id=?",
                        (corr, seg_id))
            for r in correct.diff_words(orig, corr):
                con.execute(
                    """INSERT INTO segment_corrections
                         (segment_id, word_index, char_start,
                          original_word, corrected_word)
                       VALUES (?,?,?,?,?)""",
                    (seg_id, r["word_index"], r["char_start"],
                     r["original_word"], r["corrected_word"]))
            n += 1
        con.commit()
        if n:
            _log(f"slot corrections: {n}/{len(inserted)} segment(s) corrected")
    finally:
        con.close()


def _on_result(res):
    """Pool callback: persist a finished slot's segments, run the matcher."""
    global _inflight
    slot_id = res.get("slot_id")
    try:
        if res.get("status") == "success":
            segments = res.get("segments") or []
            inserted = []  # (segment_id, text) in insertion order
            con = db.get_con()
            try:
                row = con.execute("SELECT language FROM slots WHERE id=?",
                                  (slot_id,)).fetchone()
                language = row["language"] if row else None
                for i, seg in enumerate(segments):
                    text = (seg.get("text") or "").strip()
                    if not text:
                        continue
                    cur = con.execute(
                        """INSERT INTO segments (slot_id, seg_index, start_sec, end_sec, text)
                           VALUES (?,?,?,?,?)""",
                        (slot_id, i, seg["start"], seg["end"], text))
                    con.execute(
                        "INSERT INTO segments_fts (rowid, text) VALUES (?,?)",
                        (cur.lastrowid, text))
                    inserted.append((cur.lastrowid, text))
                con.execute("UPDATE slots SET status='done', error_msg=NULL, updated_at=? WHERE id=?",
                            (db.now_iso(), slot_id))
                con.commit()
            finally:
                con.close()
            # ByT5 correction (Hindi only; no-op / graceful fallback otherwise)
            # runs OUTSIDE the write above so segments persist even if the
            # service is slow or down, and BEFORE matching so match_slot sees
            # the corrected copy. correct_texts returns the input unchanged
            # for non-Hindi / disabled / unreachable.
            try:
                _apply_corrections(inserted, language)
            except Exception:
                _log("correction error:\n" + traceback.format_exc())
            try:
                created = matcher.match_slot(slot_id)
                if created:
                    _log(f"slot {slot_id}: {created} alert(s) created")
            except Exception:
                _log("matcher error:\n" + traceback.format_exc())
            _log(f"slot {slot_id}: done ({len(segments)} segments)")
        else:
            _mark(slot_id, "error", res.get("message", "worker failed"))
            _log(f"slot {slot_id}: worker error: {(res.get('message') or '')[:300]}")
    except Exception:
        _log("result handling error:\n" + traceback.format_exc())
    finally:
        for p in (res.get("local_path"), res.get("wav_path")):
            if p and os.path.exists(p):
                try:
                    os.remove(p)
                except OSError:
                    pass
        with _inflight_lock:
            _inflight -= 1


def _on_error(exc):
    global _inflight
    _log(f"pool task raised: {exc}")
    with _inflight_lock:
        _inflight -= 1


def _dispatch_once():
    global _inflight
    with _inflight_lock:
        budget = MAX_INFLIGHT - _inflight
    if budget <= 0:
        return
    pending = db.query(
        """SELECT * FROM slots WHERE status='pending'
           ORDER BY language, air_time LIMIT ?""", (budget,))
    for slot in pending:
        try:
            local_path, is_wav = _fetch_audio(slot)
        except RecorderUnavailable:
            return  # network trouble — retry whole batch next tick
        if local_path is None:
            if slot["attempts"] + 1 >= MAX_ATTEMPTS:
                _mark(slot["id"], "error", "audio not available on recorder",
                      bump_attempts=True)
                _log(f"slot {slot['id']} ({slot['source_ref']}): giving up, no file")
            else:
                _mark(slot["id"], "pending", "audio not yet available",
                      bump_attempts=True)
            continue

        _mark(slot["id"], "processing")
        task = {"slot_id": slot["id"], "local_path": local_path,
                "is_wav": is_wav, "language": slot["language"]}
        with _inflight_lock:
            _inflight += 1
        _pool.apply_async(_run_slot_task, (task,),
                          callback=_on_result, error_callback=_on_error)
        _log(f"slot {slot['id']} ({slot['source_ref']}): submitted "
             f"({'wav' if is_wav else 'ts'}, {slot['language']})")


def _dispatch_loop():
    while True:
        try:
            _dispatch_once()
        except Exception:
            _log("dispatch error:\n" + traceback.format_exc())
        time.sleep(5)


# =============================================================
# Entry
# =============================================================

def start(worker_pool, run_slot_task):
    """Called from app.main after the pool exists."""
    global _pool, _run_slot_task
    _pool = worker_pool
    _run_slot_task = run_slot_task

    # Reconcile slots orphaned by a previous crash/restart.
    db.execute("UPDATE slots SET status='pending' WHERE status='processing'")

    os.makedirs(SPOOL_DIR, exist_ok=True)
    threading.Thread(target=_discovery_loop, daemon=True,
                     name="ingest-discovery").start()
    threading.Thread(target=_dispatch_loop, daemon=True,
                     name="ingest-dispatch").start()
    _log(f"started (poll={POLL_SEC}s backfill={BACKFILL_DAYS}d "
         f"inflight={MAX_INFLIGHT} recorder={rec.BASE_URL})")
