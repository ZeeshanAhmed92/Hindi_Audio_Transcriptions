# import os
# import gc
# import sys
# import torch
# import multiprocessing as mp
# from flask import Flask, request, jsonify
# import nemo.collections.asr as nemo_asr
# from typing import Optional, Dict, Any, List

# # Ensure utils is accessible
# sys.path.append(os.path.dirname(os.path.abspath(__file__)))
# import utils 
# from utils import preprocess_file, chunk_and_transcribe_batched, VALID_EXTS

# # --- Configuration ---
# NUM_WORKERS = 4  # Adjust based on available GPU VRAM

# # Model Mapping
# MODEL_PATHS = {
#     "hindi": "./Models/indicconformer_stt_hi_hybrid_rnnt_large.nemo",
#     "kannada": "./Models/indicconformer_stt_kn_hybrid_rnnt_large.nemo",
#     "tamil": "./Models/indicconformer_stt_ta_hybrid_rnnt_large.nemo",
#     "telugu": "./Models/indicconformer_stt_te_hybrid_rnnt_large.nemo"
# }

# # Mapping for NeMo language_id parameter
# LANG_ID_MAP = {
#     "hindi": "hi",
#     "kannada": "kn",
#     "tamil": "ta",
#     "telugu": "te"
# }

# BASE_INPUT_PATH = os.environ.get(
#     "INPUT_RECORDINGS_PATH", 
#     "/run/user/1000/gvfs/smb-share:server=192.168.39.4,share=mps/disk1/disk1-recordings"
# )

# BASE_OUTPUT_PATH = os.environ.get(
#     "TRANSCRIPTION_BASE_PATH", 
#     "./transcription_data"
# )

# # Global variables for the Flask App processes
# app = Flask(__name__)
# worker_pool: Optional[mp.Pool] = None

# # Globals specific to each worker process
# asr_model: Optional[nemo_asr.models.EncDecCTCModel] = None
# current_model_lang: Optional[str] = None

# # -----------------------------------------------------------
# # Worker Function and Pool Management
# # -----------------------------------------------------------

# def worker_init():
#     """Initializes the worker process without loading a model immediately."""
#     global asr_model, current_model_lang
#     asr_model = None
#     current_model_lang = None
#     print(f"[Worker {os.getpid()}] ✅ Worker initialized (Waiting for first task to load model).")

# def run_transcription_pipeline(task_data: Dict[str, str]) -> Dict[str, Any]:
#     """
#     Main logic: Loads/switches the model dynamically based on requested language.
#     """
#     global asr_model, current_model_lang
    
#     channel = task_data['channel']
#     date_str = task_data['date']
#     file_name = task_data['file'] 
#     full_input_path = task_data['full_input_path']
#     target_lang = task_data.get('language', 'hindi').lower()

#     # --- 1. Dynamic Model Switching ---
#     model_path = MODEL_PATHS.get(target_lang)
#     lang_id = LANG_ID_MAP.get(target_lang, "hi")

#     if not model_path:
#         return {"status": "error", "file": file_name, "message": f"Language '{target_lang}' not supported."}

#     # if current_model_lang != target_lang:
#     #     print(f"[Worker {os.getpid()}] 🔄 Switching model to: {target_lang}")
#     #     try:
#     #         # Free VRAM before loading new model
#     #         if asr_model is not None:
#     #             del asr_model
#     #             if torch.cuda.is_available():
#     #                 torch.cuda.empty_cache()
            
#     #         asr_model = nemo_asr.models.EncDecCTCModel.restore_from(model_path)
#     #         asr_model.eval()
#     #         current_model_lang = target_lang
#     #         print(f"[Worker {os.getpid()}] ✅ {target_lang} model loaded successfully.")
#     #     except Exception as e:
#     #         return {"status": "error", "file": file_name, "message": f"Failed to load model: {e}"}

#     # CHECK IF WE NEED TO SWITCH MODELS
#     if current_model_lang != target_lang:
#         print(f"[Worker {os.getpid()}] 🔄 Switching model to: {target_lang}")
        
#         try:
#             # === MEMORY CLEANUP START ===
#             if asr_model is not None:
#                 # 1. Delete the Python object
#                 del asr_model
                
#                 # 2. Force Python Garbage Collection (Crucial!)
#                 # This ensures the underlying C++ objects are actually destroyed
#                 gc.collect()
                
#                 # 3. Clear NVIDIA GPU Cache
#                 # This returns the freed VRAM to the pool so the new model can use it
#                 if torch.cuda.is_available():
#                     torch.cuda.empty_cache()
            
#             # === MEMORY CLEANUP END ===

#             # Now safe to load the new model
#             asr_model = nemo_asr.models.EncDecCTCModel.restore_from(model_path)
#             asr_model.eval()
#             current_model_lang = target_lang
#             print(f"[Worker {os.getpid()}] ✅ {target_lang} model loaded successfully.")
            
#         except Exception as e:
#             return {"status": "error", "file": file_name, "message": f"Failed to load model: {e}"}

#     # --- 2. Path Definition ---
#     base_name = os.path.splitext(file_name)[0]
#     time_str = base_name.split('.')[0]
    
#     transcript_out_dir = os.path.join(BASE_OUTPUT_PATH, "transcripts", channel, date_str) 
#     transcript_file_name = f"{channel}_{date_str}_{time_str}.txt"
#     final_transcript_path = os.path.join(transcript_out_dir, transcript_file_name)
    
#     audio_out_dir = os.path.join(BASE_OUTPUT_PATH, "audio", channel, date_str)
#     chunk_root_dir = os.path.join(BASE_OUTPUT_PATH, "chunks", channel, date_str)
#     chunk_out_dir = os.path.join(chunk_root_dir, base_name)

#     try:
#         # --- Step 3: Preprocess ---
#         wav_file = preprocess_file(full_input_path, audio_out_dir)
#         if not wav_file:
#             raise Exception("Preprocessing failed.")

#         # --- Step 4: Chunk + Transcribe ---
#         # Note: Added language_id support
#         results = chunk_and_transcribe_batched(
#             wav_file, 
#             asr_model, 
#             language_id=lang_id, 
#             chunk_sec=15, 
#             batch_size=1, 
#             out_dir=chunk_root_dir
#         )

#         # --- Step 5: Save transcript ---
#         os.makedirs(transcript_out_dir, exist_ok=True)
        
#         full_transcript_text = ""
#         with open(final_transcript_path, "w", encoding="utf-8") as f:
#             for seg in results:
#                 start, end, text = seg['start'], seg['end'], seg['text']
#                 f.write(f"{start:.2f} - {end:.2f}: {text}\n")
#                 full_transcript_text += text + " "

#         return {
#             "status": "success",
#             "file": file_name,
#             "language": target_lang,
#             "transcript_file_path": os.path.abspath(final_transcript_path),
#             "total_segments": len(results)
#         }
        
#     except Exception as e:
#         return {"status": "error", "file": file_name, "message": str(e)}
#     finally:
#         utils.delete_folder(chunk_out_dir)

# # -----------------------------------------------------------
# # Flask Routes
# # -----------------------------------------------------------

# def initialize_worker_pool():
#     global worker_pool
#     if worker_pool is None:
#         print(f"Initializing multiprocessing pool ({NUM_WORKERS} workers)...")
#         worker_pool = mp.Pool(processes=NUM_WORKERS, initializer=worker_init)

# @app.route('/transcribe', methods=['POST'])
# def submit_transcription_tasks():
#     global worker_pool
#     if worker_pool is None:
#         return jsonify({"status": "error", "message": "Pool not ready"}), 503

#     try:
#         data = request.get_json()
#         channel_input = data.get('channel')
#         dates = data.get('dates')
#         times = data.get('times')
#         requested_lang = data.get('language', 'hindi').lower()

#         if requested_lang not in MODEL_PATHS:
#             return jsonify({"status": "error", "message": f"Unsupported language: {requested_lang}"}), 400

#         # Normalize channels to list
#         channels = [channel_input] if isinstance(channel_input, str) else channel_input
        
#         tasks = []
#         for channel in channels:
#             channel_folder = os.path.join(BASE_INPUT_PATH, channel)
#             if not os.path.exists(channel_folder): continue

#             target_dates = dates if dates else [d for d in os.listdir(channel_folder) if os.path.isdir(os.path.join(channel_folder, d))]

#             for date_str in target_dates:
#                 date_folder = os.path.join(channel_folder, date_str)
#                 if not os.path.exists(date_folder): continue

#                 files = [f for f in os.listdir(date_folder) if f.lower().endswith(VALID_EXTS)]
#                 if times:
#                     files = [f for f in files if os.path.splitext(f)[0].split('.')[0] in times]

#                 for file_name in files:
#                     tasks.append({
#                         "channel": channel,
#                         "date": date_str,
#                         "file": file_name,
#                         "full_input_path": os.path.join(date_folder, file_name),
#                         "language": requested_lang
#                     })

#         if not tasks:
#             return jsonify({"status": "warning", "message": "No files found"}), 200

#         results_iterator = worker_pool.imap_unordered(run_transcription_pipeline, tasks)
#         return jsonify({"status": "batch_complete", "results": list(results_iterator)})

#     except Exception as e:
#         return jsonify({"status": "error", "message": str(e)}), 400

# if __name__ == '__main__':
#     initialize_worker_pool()
#     app.run(debug=False, host='0.0.0.0', port=5003)

# import os
# import gc
# import sys
# import uuid
# import torch
# import threading
# import multiprocessing as mp
# from flask import Flask, request, jsonify
# import nemo.collections.asr as nemo_asr
# from typing import Optional, Dict, Any, List

# # Ensure utils is accessible
# sys.path.append(os.path.dirname(os.path.abspath(__file__)))
# import utils 
# from utils import preprocess_file, chunk_and_transcribe_batched, VALID_EXTS

# # --- Configuration ---
# NUM_WORKERS = 5 
# MODEL_PATHS = {
#     "hindi": "./Models/indicconformer_stt_hi_hybrid_rnnt_large.nemo",
#     "kannada": "./Models/indicconformer_stt_kn_hybrid_rnnt_large.nemo",
#     "tamil": "./Models/indicconformer_stt_ta_hybrid_rnnt_large.nemo",
#     "telugu": "./Models/indicconformer_stt_te_hybrid_rnnt_large.nemo"
# }
# LANG_ID_MAP = {"hindi": "hi", "kannada": "kn", "tamil": "ta", "telugu": "te"}

# BASE_INPUT_PATH = os.environ.get("INPUT_RECORDINGS_PATH", "/run/user/1000/gvfs/smb-share:server=192.168.39.4,share=mps/disk1/disk1-recordings")
# BASE_OUTPUT_PATH = os.environ.get("TRANSCRIPTION_BASE_PATH", "./transcription_data")

# app = Flask(__name__)

# # --- Global State ---
# worker_pool: Optional[mp.Pool] = None
# # Dictionary to store job progress: { job_id: { "status": "...", "results": [], "total": 0, "completed": 0 } }
# jobs_status: Dict[str, Any] = {}

# # --- Worker Logic (Remains the same as your working version) ---
# asr_model: Optional[nemo_asr.models.EncDecCTCModel] = None
# current_model_lang: Optional[str] = None

# def worker_init():
#     global asr_model, current_model_lang
#     asr_model = None
#     current_model_lang = None
#     print(f"[Worker {os.getpid()}] ✅ Worker initialized.")

# def run_transcription_pipeline(task_data: Dict[str, str]) -> Dict[str, Any]:
#     global asr_model, current_model_lang
    
#     target_lang = task_data.get('language', 'hindi').lower()
#     model_path = MODEL_PATHS.get(target_lang)
#     lang_id = LANG_ID_MAP.get(target_lang, "hi")

#     if not model_path:
#         return {"status": "error", "file": task_data['file'], "message": f"Language '{target_lang}' not supported."}

#     # Dynamic Model Switching with Memory Cleanup
#     if current_model_lang != target_lang:
#         try:
#             if asr_model is not None:
#                 del asr_model
#                 gc.collect()
#                 if torch.cuda.is_available():
#                     torch.cuda.empty_cache()
            
#             asr_model = nemo_asr.models.EncDecCTCModel.restore_from(model_path)
#             asr_model.eval()
#             current_model_lang = target_lang
#         except Exception as e:
#             return {"status": "error", "file": task_data['file'], "message": f"Failed to load model: {e}"}

#     # Processing logic
#     try:
#         audio_out_dir = os.path.join(BASE_OUTPUT_PATH, "audio", task_data['channel'], task_data['date'])
#         chunk_root_dir = os.path.join(BASE_OUTPUT_PATH, "chunks", task_data['channel'], task_data['date'])
#         transcript_out_dir = os.path.join(BASE_OUTPUT_PATH, "transcripts", task_data['channel'], task_data['date'])
        
#         wav_file = preprocess_file(task_data['full_input_path'], audio_out_dir)
#         results = chunk_and_transcribe_batched(wav_file, asr_model, language_id=lang_id, out_dir=chunk_root_dir)

#         # Save transcript
#         os.makedirs(transcript_out_dir, exist_ok=True)
#         base_name = os.path.splitext(task_data['file'])[0].split('.')[0]
#         final_path = os.path.join(transcript_out_dir, f"{task_data['channel']}_{task_data['date']}_{base_name}.txt")
        
#         with open(final_path, "w", encoding="utf-8") as f:
#             for seg in results:
#                 f.write(f"{seg['start']:.2f} - {seg['end']:.2f}: {seg['text']}\n")

#         return {"status": "success", "file": task_data['file'], "path": final_path}
#     except Exception as e:
#         return {"status": "error", "file": task_data['file'], "message": str(e)}

# # -----------------------------------------------------------
# # Background Processor
# # -----------------------------------------------------------

# def background_worker(job_id: str, tasks: List[Dict]):
#     """Processes tasks in the background and updates jobs_status."""
#     global worker_pool
#     jobs_status[job_id]["status"] = "processing"
    
#     # imap_unordered handles the queueing automatically. 
#     # Even if you have 1000 tasks, only 4 will run at a time.
#     results_iterator = worker_pool.imap_unordered(run_transcription_pipeline, tasks)
    
#     for result in results_iterator:
#         jobs_status[job_id]["results"].append(result)
#         jobs_status[job_id]["completed"] += 1
        
#     jobs_status[job_id]["status"] = "completed"

# # -----------------------------------------------------------
# # Flask Routes
# # -----------------------------------------------------------

# @app.route('/transcribe', methods=['POST'])
# def submit_tasks():
#     data = request.get_json()
#     channel_input = data.get('channel')
#     dates = data.get('dates')
#     times = data.get('times')
#     requested_lang = data.get('language', 'hindi').lower()

#     channels = [channel_input] if isinstance(channel_input, str) else channel_input
#     tasks = []

#     for channel in channels:
#         channel_folder = os.path.join(BASE_INPUT_PATH, channel)
#         if not os.path.exists(channel_folder): continue
#         target_dates = dates if dates else [d for d in os.listdir(channel_folder) if os.path.isdir(os.path.join(channel_folder, d))]

#         for d_str in target_dates:
#             date_folder = os.path.join(channel_folder, d_str)
#             if not os.path.exists(date_folder): continue
#             files = [f for f in os.listdir(date_folder) if f.lower().endswith(VALID_EXTS)]
#             if times:
#                 files = [f for f in files if os.path.splitext(f)[0].split('.')[0] in times]
            
#             for f_name in files:
#                 tasks.append({
#                     "channel": channel, "date": d_str, "file": f_name,
#                     "full_input_path": os.path.join(date_folder, f_name),
#                     "language": requested_lang
#                 })

#     if not tasks:
#         return jsonify({"status": "error", "message": "No files found"}), 404

#     # Create a unique Job ID
#     job_id = str(uuid.uuid4())
#     jobs_status[job_id] = {
#         "status": "queued",
#         "total": len(tasks),
#         "completed": 0,
#         "results": [],
#         "language": requested_lang
#     }

#     # Start the background thread
#     thread = threading.Thread(target=background_worker, args=(job_id, tasks))
#     thread.start()

#     return jsonify({
#         "status": "accepted",
#         "job_id": job_id,
#         "message": f"Queued {len(tasks)} files for transcription across {len(channels)} channels."
#     }), 202

# @app.route('/status/<job_id>', methods=['GET'])
# def get_status(job_id):
#     job = jobs_status.get(job_id)
#     if not job:
#         return jsonify({"status": "error", "message": "Job ID not found"}), 404
    
#     return jsonify(job)

# if __name__ == '__main__':
#     # Initialize pool once at startup
#     worker_pool = mp.Pool(processes=NUM_WORKERS, initializer=worker_init)
#     app.run(debug=False, host='0.0.0.0', port=5003)

import os
import gc
import sys
import uuid
import torch
import threading
import multiprocessing as mp
from flask import Flask, request, jsonify
import nemo.collections.asr as nemo_asr
from typing import Optional, Dict, Any, List

import utils 
from utils import VALID_EXTS

# --- Config ---
NUM_WORKERS = 5 
MODEL_PATHS = {
    "hindi": "./Models/indicconformer_stt_hi_hybrid_rnnt_large.nemo",
    "kannada": "./Models/indicconformer_stt_kn_hybrid_rnnt_large.nemo",
    "tamil": "./Models/indicconformer_stt_ta_hybrid_rnnt_large.nemo",
    "telugu": "./Models/indicconformer_stt_te_hybrid_rnnt_large.nemo"
}
LANG_ID_MAP = {"hindi": "hi", "kannada": "kn", "tamil": "ta", "telugu": "te"}

BASE_INPUT_PATH = os.environ.get("INPUT_RECORDINGS_PATH", "/run/user/1000/gvfs/smb-share:server=192.168.39.4,share=mps/disk1/disk1-recordings")
BASE_OUTPUT_PATH = os.environ.get("TRANSCRIPTION_BASE_PATH", "./transcription_data")

app = Flask(__name__)

# --- Global State ---
worker_pool: Optional[mp.Pool] = None
jobs_status: Dict[str, Any] = {}
manager = None
cancelled_jobs_list = None

# --- Worker Logic ---
asr_model: Optional[nemo_asr.models.EncDecCTCModel] = None
current_model_lang: Optional[str] = None

def worker_init(shared_list):
    global asr_model, current_model_lang, cancelled_jobs
    asr_model = None
    current_model_lang = None
    cancelled_jobs = shared_list
    print(f"[Worker {os.getpid()}] ✅ Ready.")

def run_task(task):
    global asr_model, current_model_lang, cancelled_jobs
    
    job_id = task['job_id']
    target_lang = task['language']
    
    # Check if cancelled before starting
    if job_id in cancelled_jobs:
        return {"status": "cancelled", "file": task['file']}

    # Model Switching
    if current_model_lang != target_lang:
        print(f"[Worker {os.getpid()}] 🔄 Loading {target_lang}...")
        if asr_model is not None:
            del asr_model
            gc.collect()
            torch.cuda.empty_cache()
        
        asr_model = nemo_asr.models.EncDecCTCModel.restore_from(MODEL_PATHS[target_lang])
        asr_model.eval()
        current_model_lang = target_lang

    try:
        # Paths
        audio_dir = os.path.join(BASE_OUTPUT_PATH, "audio", task['channel'], task['date'])
        chunk_dir = os.path.join(BASE_OUTPUT_PATH, "chunks", task['channel'], task['date'])
        trans_dir = os.path.join(BASE_OUTPUT_PATH, "transcripts", task['channel'], task['date'])
        
        # Process
        wav = utils.preprocess_file(task['full_path'], audio_dir)
        
        results = utils.chunk_and_transcribe_batched(
            wav, asr_model, LANG_ID_MAP[target_lang], job_id, cancelled_jobs, out_dir=chunk_dir
        )

        # Check for cancellation again
        if job_id in cancelled_jobs:
            return {"status": "cancelled", "file": task['file']}

        # Save
        os.makedirs(trans_dir, exist_ok=True)
        base_name = os.path.splitext(task['file'])[0].split('.')[0]
        out_file = os.path.join(trans_dir, f"{task['channel']}_{task['date']}_{base_name}.txt")
        
        with open(out_file, "w", encoding="utf-8") as f:
            for seg in results:
                f.write(f"{seg['start']:.2f} - {seg['end']:.2f}: {seg['text']}\n")

        return {"status": "success", "file": task['file'], "path": out_file}
    except Exception as e:
        return {"status": "error", "file": task['file'], "message": str(e)}
    finally:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

# --- Background Processor ---
def background_executor(job_id, tasks):
    global worker_pool
    jobs_status[job_id]["status"] = "processing"
    
    results_iterator = worker_pool.imap_unordered(run_task, tasks)
    for res in results_iterator:
        jobs_status[job_id]["results"].append(res)
        jobs_status[job_id]["completed"] += 1
    
    if jobs_status[job_id]["status"] != "cancelled":
        jobs_status[job_id]["status"] = "completed"

# --- Routes ---
@app.route('/transcribe', methods=['POST'])
def transcribe():
    data = request.get_json()
    channels = data.get('channel')
    if isinstance(channels, str): channels = [channels]
    
    tasks = []
    job_id = str(uuid.uuid4())
    requested_lang = data.get('language', 'hindi').lower()

    for chan in channels:
        chan_path = os.path.join(BASE_INPUT_PATH, chan)
        if not os.path.exists(chan_path): continue
        for d_str in (data.get('dates') or os.listdir(chan_path)):
            d_path = os.path.join(chan_path, d_str)
            if not os.path.exists(d_path): continue
            files = [f for f in os.listdir(d_path) if f.lower().endswith(VALID_EXTS)]
            for f in files:
                tasks.append({
                    "job_id": job_id, "channel": chan, "date": d_str, 
                    "file": f, "full_path": os.path.join(d_path, f), "language": requested_lang
                })

    if not tasks: return jsonify({"error": "No files found"}), 404

    jobs_status[job_id] = {"status": "queued", "total": len(tasks), "completed": 0, "results": []}
    threading.Thread(target=background_executor, args=(job_id, tasks)).start()
    
    return jsonify({"job_id": job_id, "status": "accepted", "total_files": len(tasks)}), 202

@app.route('/status/<job_id>', methods=['GET'])
def get_status(job_id):
    return jsonify(jobs_status.get(job_id, {"error": "Not found"}))

@app.route('/cancel/<job_id>', methods=['POST'])
def cancel(job_id):
    if job_id in jobs_status:
        cancelled_jobs_list.append(job_id)
        jobs_status[job_id]["status"] = "cancelled"
        return jsonify({"message": f"Job {job_id} cancelled."}), 200
    return jsonify({"error": "Job not found"}), 404

if __name__ == '__main__':
    mp.set_start_method('spawn', force=True)
    manager = mp.Manager()
    cancelled_jobs_list = manager.list()
    worker_pool = mp.Pool(processes=NUM_WORKERS, initializer=worker_init, initargs=(cancelled_jobs_list,))
    
    app.run(debug=False, host='0.0.0.0', port=5003)