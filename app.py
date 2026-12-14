import os
import gc
import time
import uuid
import json
import torch
import threading
import traceback
import multiprocessing as mp
import soundfile as sf
from datetime import datetime
from flask import Flask, request, jsonify
import nemo.collections.asr as nemo_asr
from omegaconf import OmegaConf
from typing import Optional, Dict, Any, List

import languages
import utils
from utils import select_recording_files

import db as dash_db
import governor
import ingest
import dashboard
from dashboard import bp as dashboard_bp

# --- Config ---
# Each worker that loads a model holds ~2 GB RAM (+VRAM); size the pool to
# the machine. 4 is what a 12 GB card fits at batch 4, so asking for more only
# makes plan_workers() log a request it immediately overrides.
NUM_WORKERS = int(os.environ.get("TRANSCRIPTION_WORKERS", "4"))
# All 22 IndicConformer checkpoints, from the single table in languages.py.
# A worker holds ONE of these at a time — _ensure_model swaps on a language
# change — so the count here costs disk, not VRAM.
MODEL_PATHS = languages.MODEL_PATHS
LANG_ID_MAP = languages.LANG_ID_MAP

BASE_INPUT_PATH  = os.environ.get(
    "INPUT_RECORDINGS_PATH",
    "/run/user/1000/gvfs/smb-share:server=192.168.39.7,share=mps/disk1/temp_recordings"
)
BASE_OUTPUT_PATH = os.environ.get("TRANSCRIPTION_BASE_PATH", "./transcription_data")

app = Flask(__name__)
# debug=False means Jinja compiles each template once and caches it for the life
# of the process — so an edited page keeps serving its startup version until the
# whole pipeline is restarted, which looked exactly like a change that had not
# been made. One stat() per render is cheaper than that confusion.
app.config["TEMPLATES_AUTO_RELOAD"] = True
app.jinja_env.auto_reload = True
app.register_blueprint(dashboard_bp)
dashboard.init_app(app)

# --- Global State ---
worker_pool:          Optional[mp.Pool] = None
jobs_status:          Dict[str, Any]    = {}
manager               = None
cancelled_jobs_list   = None

# --- Worker Globals (per-process) ---
asr_model:            Optional[nemo_asr.models.EncDecCTCModel] = None
current_model_lang:   Optional[str] = None


# =============================================================
# DATABASE LAYER
# =============================================================

def init_db():
    """Create the schema if it is not there.

    `jobs` and `transcriptions` are the legacy tables behind the /transcribe
    job API. They used to be created here in SQLite's dialect; they now live in
    pg_schema.sql with everything else, so the whole database is described in
    one file.

        jobs           one submission: status, language, file counts
        transcriptions one audio file's result; content is a JSON array of
                       {"start","end","text"}. UNIQUE(job_id, channel,
                       filename, date) is what makes /resume idempotent.
    """
    dash_db.init_dashboard_db()


def db_create_job(job_id: str, language: str, total_files: int):
    con = dash_db.get_con()
    con.execute(
        "INSERT INTO jobs (job_id, status, language, total_files, completed_files, created_at) VALUES (%s,%s,%s,%s,0,%s)",
        (job_id, "queued", language, total_files, datetime.utcnow().isoformat())
    )
    con.commit()
    con.close()


def db_update_job_status(job_id: str, status: str, completed_files: int = None):
    con = dash_db.get_con()
    if completed_files is not None:
        con.execute(
            "UPDATE jobs SET status=%s, completed_files=%s WHERE job_id=%s",
            (status, completed_files, job_id)
        )
    else:
        con.execute("UPDATE jobs SET status=%s WHERE job_id=%s", (status, job_id))
    con.commit()
    con.close()


def db_update_total_files(job_id: str, total_files: int):
    """Used by /resume to correct total_files after counting already-done files."""
    con = dash_db.get_con()
    con.execute("UPDATE jobs SET total_files=%s WHERE job_id=%s", (total_files, job_id))
    con.commit()
    con.close()


def db_save_transcription(job_id: str, channel: str, filename: str, date: str,
                           segments: list, file_status: str, error_msg: str = None) -> bool:
    """
    Saves one audio file's result to the transcriptions table.

    Returns True  if a NEW row was inserted  (counter should be incremented).
    Returns False if the row already existed (duplicate from a resume — skip counter).

    INSERT OR IGNORE uses the UNIQUE(job_id, channel, filename, date) constraint
    as an atomic deduplication gate.
    """
    recorded_at = None
    try:
        time_part   = os.path.splitext(filename)[0].split('.')[0]   # "10_00_00"
        recorded_at = f"{date} {time_part.replace('_', ':')}"        # "2024-01-15 10:00:00"
    except Exception:
        pass

    con = dash_db.get_con()
    cur = con.execute(
        """INSERT INTO transcriptions
               (job_id, channel, filename, date, recorded_at, content, file_status, error_msg, saved_at)
           VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s)
               ON CONFLICT DO NOTHING""",
        (
            job_id, channel, filename, date, recorded_at,
            json.dumps(segments, ensure_ascii=False),
            file_status, error_msg,
            datetime.utcnow().isoformat()
        )
    )
    con.commit()
    inserted = cur.rowcount == 1   # 0 means row already existed (IGNORE fired)
    con.close()
    return inserted


def db_get_job(job_id: str) -> Optional[dict]:
    con = dash_db.get_con()
    row = con.execute("SELECT * FROM jobs WHERE job_id=%s", (job_id,)).fetchone()
    con.close()
    return dict(row) if row else None


def db_get_completed_files(job_id: str) -> set:
    """
    Returns a set of (channel, filename, date) tuples already saved for this job.
    Used by /resume to skip files completed before cancellation.
    """
    con  = dash_db.get_con()
    rows = con.execute(
        "SELECT channel, filename, date FROM transcriptions WHERE job_id=%s", (job_id,)
    ).fetchall()
    con.close()
    return {(r[0], r[1], r[2]) for r in rows}


def db_count_completed(job_id: str) -> int:
    con   = dash_db.get_con()
    count = con.execute(
        "SELECT COUNT(*) FROM transcriptions WHERE job_id=%s", (job_id,)
    ).fetchone()[0]
    con.close()
    return count


def db_get_transcriptions(job_id: str, page: int = 1, page_size: int = 100) -> dict:
    """Returns paginated transcription records for a job."""
    offset = (page - 1) * page_size
    con    = dash_db.get_con()

    total = con.execute(
        "SELECT COUNT(*) FROM transcriptions WHERE job_id=%s", (job_id,)
    ).fetchone()[0]

    rows = con.execute(
        """SELECT channel, filename, date, recorded_at, content, file_status, error_msg, saved_at
           FROM transcriptions WHERE job_id=%s ORDER BY id
           LIMIT %s OFFSET %s""",
        (job_id, page_size, offset)
    ).fetchall()
    con.close()

    records = []
    for r in rows:
        row_dict = dict(r)
        try:
            row_dict["content"] = json.loads(row_dict["content"])
        except Exception:
            pass
        records.append(row_dict)

    return {
        "total_records": total,
        "page":          page,
        "page_size":     page_size,
        "total_pages":   -(-total // page_size),
        "records":       records
    }


# =============================================================
# WORKER LOGIC (runs in child processes)
# =============================================================

def worker_init(shared_list):
    global asr_model, current_model_lang, cancelled_jobs
    asr_model          = None
    current_model_lang = None
    cancelled_jobs     = shared_list
    print(f"[Worker {os.getpid()}] Ready.")


def _ensure_model(target_lang):
    """Dynamic model switching (shared by legacy jobs and slot ingest)."""
    global asr_model, current_model_lang
    if current_model_lang != target_lang:
        print(f"[Worker {os.getpid()}] Loading {target_lang} model...")
        if asr_model is not None:
            # Rebind to None (not `del`): if the load below raises, the global
            # must stay defined or every later task in this worker NameErrors.
            asr_model = None
            gc.collect()
            torch.cuda.empty_cache()
        current_model_lang = None   # only valid once the load succeeds
        asr_model          = nemo_asr.models.EncDecCTCModel.restore_from(MODEL_PATHS[target_lang])
        asr_model.change_decoding_strategy(
            OmegaConf.create({"strategy": "greedy_batch"}),
            decoder_type="rnnt",
        )
        asr_model.eval()
        current_model_lang = target_lang


def run_task(task):
    global asr_model, current_model_lang, cancelled_jobs

    job_id      = task['job_id']
    target_lang = task['language']

    if job_id in cancelled_jobs:
        return {"status": "cancelled", "file": task['file'],
                "channel": task['channel'], "date": task['date'], "segments": []}

    if target_lang != "english" and utils.ASR_ENGINE != "indic":
        _ensure_model(target_lang)

    t0    = time.perf_counter()
    stats = {}

    try:
        audio_dir = os.path.join(BASE_OUTPUT_PATH, "audio",       task['channel'], task['date'])
        chunk_dir = os.path.join(BASE_OUTPUT_PATH, "chunks",      task['channel'], task['date'])
        trans_dir = os.path.join(BASE_OUTPUT_PATH, "transcripts", task['channel'], task['date'])

        wav      = utils.preprocess_file(task['full_path'], audio_dir)
        if target_lang == "english":
            # Offloaded to the Parakeet service (see utils.ENGLISH_ASR_URL) —
            # its NeMo 2.x checkpoints can't load in this venv's forked 1.23.
            segments = utils.transcribe_english_remote(wav)
        elif utils.ASR_ENGINE == "indic":
            # Same reason as English: this checkpoint's code needs transformers
            # >= 4.54, which cannot live in the venv NeMo 1.23 pins to 4.46.
            segments = utils.transcribe_indic_remote(wav, LANG_ID_MAP[target_lang])
        else:
            segments = utils.chunk_and_transcribe_batched(
                wav, asr_model, LANG_ID_MAP[target_lang], job_id, cancelled_jobs,
                out_dir=chunk_dir, stats=stats
            )

        if job_id in cancelled_jobs:
            return {"status": "cancelled", "file": task['file'],
                    "channel": task['channel'], "date": task['date'], "segments": segments}

        # Save .txt file (kept for backward compatibility)
        os.makedirs(trans_dir, exist_ok=True)
        base_name = os.path.splitext(task['file'])[0].split('.')[0]
        out_file  = os.path.join(trans_dir, f"{task['channel']}_{task['date']}_{base_name}.txt")
        with open(out_file, "w", encoding="utf-8") as f:
            for seg in segments:
                f.write(f"{seg['start']:.2f} - {seg['end']:.2f}: {seg['text']}\n")

        proc_sec  = round(time.perf_counter() - t0, 3)
        audio_sec = _audio_seconds(wav)
        rtf       = f"{audio_sec / proc_sec:.1f}x" if audio_sec and proc_sec else "n/a"
        print(f"[job {job_id}] {task['channel']}/{task['date']}/{task['file']}: "
              f"done in {proc_sec:.1f}s ({audio_sec or 0:.0f}s audio, {rtf} realtime, "
              f"{stats.get('n_chunks', 0)} chunks, {len(segments)} segments)", flush=True)

        return {"status": "success", "file": task['file'],
                "channel": task['channel'], "date": task['date'],
                "segments": segments, "txt_path": out_file,
                "proc_sec": proc_sec, "audio_sec": audio_sec,
                "worker_pid": os.getpid(), **stats}

    except Exception:
        return {"status": "error", "file": task['file'],
                "channel": task['channel'], "date": task['date'],
                "segments": [], "message": traceback.format_exc(),
                "proc_sec": round(time.perf_counter() - t0, 3),
                "worker_pid": os.getpid(), **stats}
    finally:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def _audio_seconds(path: Optional[str]) -> Optional[float]:
    """Duration of a decoded audio file, or None if it can't be read. The
    recorder does not populate slots.duration_sec in practice, so this is what
    makes realtime-factor computable."""
    if not path:
        return None
    try:
        return round(sf.info(path).duration, 3)
    except Exception:
        return None


def run_slot_task(task):
    """Continuous-ingest worker: transcribe one recorder slot's audio.

    task = {slot_id, local_path, is_wav, language}. The .wav sidecar is
    already 16 kHz mono so it skips preprocessing; a .ts goes through the
    same ffmpeg path as legacy files.

    Every return carries proc_sec / worker_pid / audio_sec plus the decode
    stats, so the caller can report elapsed time and throughput per slot.
    """
    global cancelled_jobs

    slot_id     = task['slot_id']
    target_lang = task['language']
    local_path  = task['local_path']
    wav_path    = None
    wav         = None
    t0          = time.perf_counter()
    stats       = {}

    def _timing():
        return {"proc_sec": round(time.perf_counter() - t0, 3),
                "worker_pid": os.getpid(),
                "audio_sec": _audio_seconds(wav),
                **stats}

    try:
        # Only load a local .nemo when this worker will actually decode with
        # one. Under ASR_ENGINE=indic the decode happens in the service on
        # :5007, so loading here would pin ~1.4 GB of VRAM per worker for a
        # model nothing calls — and would reintroduce the reload stall on a
        # language change that a single multilingual checkpoint removes.
        if target_lang != "english" and utils.ASR_ENGINE != "indic":
            _ensure_model(target_lang)

        if task.get('is_wav'):
            wav = local_path
        else:
            wav = utils.preprocess_file(local_path, os.path.dirname(local_path))
            wav_path = wav
            if wav is None:
                return {"slot_id": slot_id, "status": "error", "segments": [],
                        "local_path": local_path,
                        "message": "ffmpeg preprocessing failed", **_timing()}

        if target_lang == "english":
            segments = utils.transcribe_english_remote(wav)
        elif utils.ASR_ENGINE == "indic":
            segments = utils.transcribe_indic_remote(
                wav, LANG_ID_MAP[target_lang])
        else:
            chunk_dir = os.path.join(BASE_OUTPUT_PATH, "ingest_chunks")
            segments  = utils.chunk_and_transcribe_batched(
                wav, asr_model, LANG_ID_MAP[target_lang],
                f"slot-{slot_id}", cancelled_jobs, out_dir=chunk_dir,
                stats=stats
            )
        return {"slot_id": slot_id, "status": "success", "segments": segments,
                "local_path": local_path, "wav_path": wav_path, **_timing()}

    except Exception:
        return {"slot_id": slot_id, "status": "error", "segments": [],
                "local_path": local_path, "wav_path": wav_path,
                "message": traceback.format_exc(), **_timing()}
    finally:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


# =============================================================
# BACKGROUND EXECUTOR (runs in a Flask thread)
# =============================================================

def background_executor(job_id, tasks):
    global worker_pool

    db_update_job_status(job_id, "processing")
    jobs_status[job_id]["status"] = "processing"

    for res in worker_pool.imap_unordered(run_task, tasks):
        # db_save_transcription returns True only if this is a NEW row.
        # On a resumed job some files may already be in the DB — those return False
        # and must NOT increment the counter to avoid completed > total.
        was_new = db_save_transcription(
            job_id      = job_id,
            channel     = res.get("channel", ""),
            filename    = res.get("file",    ""),
            date        = res.get("date",    ""),
            segments    = res.get("segments", []),
            file_status = res["status"],
            error_msg   = res.get("message") if res["status"] == "error" else None
        )

        if was_new:
            jobs_status[job_id]["completed"] += 1
            db_update_job_status(job_id, "processing",
                                 completed_files=jobs_status[job_id]["completed"])

    final_status = "cancelled" if jobs_status[job_id]["status"] == "cancelled" else "completed"
    jobs_status[job_id]["status"] = final_status
    db_update_job_status(job_id, final_status,
                         completed_files=jobs_status[job_id]["completed"])


# =============================================================
# FLASK ROUTES
# =============================================================

# The /transcribe family reads the SMB mount, keys work by filename into the
# `transcriptions` table and writes .txt files. That output is not `segments`,
# so it is not searchable, matchable or playable in the dashboard. Queue jobs
# (POST /api/dash/jobs) supersede it: they pull from the recorder and land in
# the same tables as continuous ingest. These routes keep working unchanged —
# only this advisory flag is new.
DEPRECATION = {
    "deprecated": True,
    "superseded_by": "POST /api/dash/jobs",
}


@app.route('/transcribe', methods=['POST'])
def transcribe():
    data         = request.get_json()
    channels     = data.get('channel')
    if isinstance(channels, str):
        channels = [channels]

    job_id         = str(uuid.uuid4())
    requested_lang = data.get('language', 'hindi').lower()
    times          = data.get('times')   # optional list of time prefixes e.g. ["09", "10"]
    tasks          = []

    for chan in channels:
        chan_path = os.path.join(BASE_INPUT_PATH, chan)
        if not os.path.exists(chan_path):
            continue
        for d_str in (data.get('dates') or os.listdir(chan_path)):
            d_path = os.path.join(chan_path, d_str)
            if not os.path.exists(d_path):
                continue
            for f in select_recording_files(d_path, times):
                tasks.append({
                    "job_id":    job_id,
                    "channel":   chan,
                    "date":      d_str,
                    "file":      f,
                    "full_path": os.path.join(d_path, f),
                    "language":  requested_lang
                })

    if not tasks:
        return jsonify({"error": "No files found"}), 404

    jobs_status[job_id] = {"status": "queued", "total": len(tasks), "completed": 0}
    db_create_job(job_id, requested_lang, len(tasks))

    threading.Thread(target=background_executor, args=(job_id, tasks)).start()

    return jsonify({"job_id": job_id, "status": "accepted",
                    "total_files": len(tasks), **DEPRECATION}), 202


@app.route('/resume/<job_id>', methods=['POST'])
def resume(job_id):
    """
    Resumes a cancelled (or interrupted) job.

    Send the same JSON body as the original /transcribe call.
    The endpoint will:
      1. Look up which (channel, filename, date) combos are already in the DB.
      2. Build the full task list from the filesystem.
      3. Remove already-completed tasks.
      4. Fix total_files = already_done + remaining  (prevents completed > total).
      5. Restart background processing for remaining tasks only.

    Example:
        POST /resume/<job_id>
        Body: {"channel": "NDTVIndia", "dates": ["2024-01-15"], "language": "telugu"}
    """
    job = db_get_job(job_id)
    if not job:
        return jsonify({"error": "Job not found"}), 404

    if job["status"] == "processing":
        return jsonify({"error": "Job is already running"}), 400

    data         = request.get_json()
    channels     = data.get('channel')
    if isinstance(channels, str):
        channels = [channels]

    requested_lang = data.get('language', job["language"]).lower()
    times          = data.get('times')

    # --- Build full task list from filesystem (same logic as /transcribe) ---
    all_tasks = []
    for chan in channels:
        chan_path = os.path.join(BASE_INPUT_PATH, chan)
        if not os.path.exists(chan_path):
            continue
        for d_str in (data.get('dates') or os.listdir(chan_path)):
            d_path = os.path.join(chan_path, d_str)
            if not os.path.exists(d_path):
                continue
            for f in select_recording_files(d_path, times):
                all_tasks.append({
                    "job_id":    job_id,
                    "channel":   chan,
                    "date":      d_str,
                    "file":      f,
                    "full_path": os.path.join(d_path, f),
                    "language":  requested_lang
                })

    if not all_tasks:
        return jsonify({"error": "No files found on filesystem"}), 404

    # --- Filter out already-completed files ---
    done_set     = db_get_completed_files(job_id)   # set of (channel, filename, date)
    already_done = len(done_set)
    remaining    = [t for t in all_tasks
                    if (t['channel'], t['file'], t['date']) not in done_set]

    if not remaining:
        # Everything already done — mark completed
        db_update_job_status(job_id, "completed", completed_files=already_done)
        db_update_total_files(job_id, already_done)
        jobs_status[job_id] = {"status": "completed", "total": already_done, "completed": already_done}
        return jsonify({
            "job_id":          job_id,
            "status":          "completed",
            "message":         "All files were already processed. Job marked complete.",
            "total_files":     already_done,
            "completed_files": already_done,
            **DEPRECATION
        }), 200

    # --- Fix total_files so completed never exceeds it ---
    correct_total = already_done + len(remaining)
    db_update_total_files(job_id, correct_total)

    # --- Reset in-memory state — start counter from where we left off ---
    jobs_status[job_id] = {
        "status":    "queued",
        "total":     correct_total,
        "completed": already_done
    }

    # Remove job_id from cancelled list so workers will process it again
    if job_id in cancelled_jobs_list:
        try:
            cancelled_jobs_list.remove(job_id)
        except ValueError:
            pass

    db_update_job_status(job_id, "queued", completed_files=already_done)

    threading.Thread(target=background_executor, args=(job_id, remaining)).start()

    return jsonify({
        "job_id":          job_id,
        "status":          "accepted",
        "already_done":    already_done,
        "remaining_files": len(remaining),
        "total_files":     correct_total,
        "message":         f"Resuming {len(remaining)} remaining files (skipped {already_done} already done).",
        **DEPRECATION
    }), 202


@app.route('/cancel/<job_id>', methods=['POST'])
def cancel(job_id):
    if job_id not in jobs_status:
        return jsonify({"error": "Job not found"}), 404

    cancelled_jobs_list.append(job_id)
    jobs_status[job_id]["status"] = "cancelled"
    db_update_job_status(job_id, "cancelled")

    # Cancellation is cooperative: cancelled_jobs_list is a Manager().list()
    # shared with every worker, and the decode loop checks it once per chunk
    # (utils.chunk_and_transcribe_batched), so in-flight files stop within a
    # chunk on their own.
    #
    # We deliberately do NOT terminate and rebuild the pool here. That pool is
    # shared with continuous ingest, and tearing it down mid-task meant the
    # ingest callbacks never fired: its in-flight counter never decremented
    # (so after two cancels its budget was permanently zero) and its reference
    # pointed at a dead pool, making every later dispatch raise "Pool not
    # running" into a swallowed except — ingest stopped transcribing until the
    # process was restarted, leaving slots stuck in 'processing'.
    print(f"🛑 Job {job_id} cancelled; workers will stop at the next chunk.")

    return jsonify({"message": f"Job {job_id} cancelled."}), 200


@app.route('/status/<job_id>', methods=['GET'])
def get_status(job_id):
    """
    GET /status/<job_id>?page=1&page_size=100

    Response:
    {
        "job_id": "...",
        "status": "completed",
        "language": "hindi",
        "total_files": 150,
        "completed_files": 150,
        "created_at": "...",
        "transcriptions": {
            "total_records": 1500,
            "page": 1, "page_size": 100, "total_pages": 15,
            "records": [
                {
                    "channel": "...", "filename": "...", "date": "...",
                    "recorded_at": "...",
                    "content": [{"start": 0.0, "end": 15.0, "text": "..."}],
                    "file_status": "success",
                    "error_msg": null,
                    "saved_at": "..."
                }
            ]
        }
    }
    """
    job = db_get_job(job_id)
    if not job:
        return jsonify({"error": "Job not found"}), 404

    page      = request.args.get('page',      1,   type=int)
    page_size = request.args.get('page_size', 100, type=int)
    page_size = min(page_size, 500)

    return jsonify({**job, "transcriptions": db_get_transcriptions(job_id, page, page_size)})


@app.route('/jobs', methods=['GET'])
def list_jobs():
    """List all jobs with progress summary (no transcription data)."""
    con = dash_db.get_con()
    rows = con.execute("SELECT * FROM jobs ORDER BY created_at DESC").fetchall()
    con.close()
    return jsonify([dict(r) for r in rows])


# =============================================================
# ENTRYPOINT
# =============================================================

if __name__ == '__main__':
    mp.set_start_method('spawn', force=True)

    init_db()                     # legacy tables (jobs, transcriptions)
    dash_db.init_dashboard_db()   # dashboard tables (channels, keywords, slots, alerts)

    # Size the pool to VRAM before creating it. Every worker loads its own copy
    # of the model on first use and holds it for the life of the process, so
    # the worker count — not the in-flight count — is what actually determines
    # peak VRAM. Getting this wrong is what makes the box fall over.
    #
    # Under ASR_ENGINE=indic no worker loads a model (see run_slot_task): they
    # hand a path to :5007 or :5006 and wait. VRAM sizing then measured the
    # services, not the pool — after a restart with 4.5 GB free it planned ONE
    # worker, and every slot ran download -> decode -> next with the GPU idle
    # through each ~10 s download (76 hours of audio per clock hour against
    # ~89 arriving, 2026-10-06).
    gpu_in_pool = utils.ASR_ENGINE != "indic"
    # The per-language .nemo files were deleted 2026-10-19. Refuse to start on
    # the nemo path without them rather than fail every non-English slot.
    missing = [p for p in MODEL_PATHS.values() if not os.path.exists(p)]
    if gpu_in_pool and missing:
        raise SystemExit(f"[startup] ASR_ENGINE={utils.ASR_ENGINE} needs the "
                         f"IndicConformer .nemo files in ./Models; {len(missing)} "
                         f"missing (e.g. {missing[0]}). Re-download them or "
                         f"set ASR_ENGINE=indic.")
    if gpu_in_pool:
        workers, why = governor.plan_workers(NUM_WORKERS, utils.ASR_BATCH)
    else:
        workers = NUM_WORKERS
        why = (f"ASR_ENGINE=indic, workers hold no model -> using "
               f"{workers} (TRANSCRIPTION_WORKERS), not sized to VRAM")
    print(f"[startup] workers: {why}", flush=True)

    manager             = mp.Manager()
    cancelled_jobs_list = manager.list()
    worker_pool         = mp.Pool(
        processes   = workers,
        initializer = worker_init,
        initargs    = (cancelled_jobs_list,)
    )

    governor.start(workers, ingest.SPOOL_DIR,
                   log=lambda m: print(f"[governor] {m}", flush=True),
                   gpu_in_pool=gpu_in_pool)
    ingest.start(worker_pool, run_slot_task, cancelled_jobs_list,
                 language_affinity=gpu_in_pool)

    app.run(debug=False, host='0.0.0.0', port=5003, threaded=True)