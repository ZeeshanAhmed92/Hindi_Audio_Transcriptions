# app.py (Updated for Dynamic Date/Time and File Handling)
import os
import sys
import utils 
import torch
import multiprocessing as mp
from flask import Flask, request, jsonify
import nemo.collections.asr as nemo_asr
from typing import Optional, Dict, Any, List
from utils import preprocess_file, chunk_and_transcribe_batched, VALID_EXTS

# Add the directory containing utils.py to the path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

# --- Configuration ---
NUM_WORKERS = 5 
# Base path for input files (must be accessible by the server)
BASE_INPUT_PATH = os.environ.get(
    "INPUT_RECORDINGS_PATH", 
    "/run/user/1000/gvfs/smb-share:server=192.168.39.4,share=mps/disk1/disk1-recordings"
)
# Base path for *output* files (audio, transcripts, chunks)
BASE_OUTPUT_PATH = os.environ.get(
    "TRANSCRIPTION_BASE_PATH", 
    "./transcription_data"
)
MODEL_PATH = "./indicconformer_stt_hi_hybrid_rnnt_large.nemo"
# MODEL_PATH = "./indicconformer_stt_multi_hybrid_rnnt_600m.nemo"
# MODEL_PATH = "./Conformer-CTC-BPE-Large.nemo"

# Global variables for the Flask App
app = Flask(__name__)
worker_pool: Optional[mp.Pool] = None
asr_model: Optional[nemo_asr.models.EncDecCTCModel] = None

# -----------------------------------------------------------
# Worker Function and Pool Management (No core changes needed)
# -----------------------------------------------------------
def worker_init(model_path: str):
    # ... (worker_init function remains the same as previous response) ...
    global asr_model
    try:
        if os.path.exists(model_path):
            print(f"[Worker {os.getpid()}] ⏳ Loading ASR model...")
            with torch.no_grad():
                asr_model = nemo_asr.models.EncDecCTCModel.restore_from(model_path)
                asr_model.eval()
            print(f"[Worker {os.getpid()}] ✅ ASR Model loaded.")
        else:
            print(f"[Worker {os.getpid()}] ❌ MODEL FILE NOT FOUND: {model_path}")
            asr_model = None
    except Exception as e:
        print(f"[Worker {os.getpid()}] ❌ Failed to load ASR model: {e}")
        asr_model = None


def run_transcription_pipeline(task_data: Dict[str, str]) -> Dict[str, Any]:
    """
    The main transcription logic executed by a worker process.
    Uses a try...finally block to guarantee chunk deletion.
    """
    global asr_model 
    
    if asr_model is None:
        return {"status": "error", "message": "ASR Model not available in worker process."}

    channel = task_data['channel']
    date_str = task_data['date']
    file_name = task_data['file'] 
    full_input_path = task_data['full_input_path']

    # --- Path Definition ---
    base_name = os.path.splitext(file_name)[0]
    time_str = base_name.split('.')[0]
    
    # 🌟 CHANGE 1: Include date_str in the transcript output directory
    transcript_out_dir = os.path.join(BASE_OUTPUT_PATH, "transcripts", channel, date_str) 
    
    # The filename itself remains the same: CHANNEL_DATE_TIME.txt
    transcript_file_name = f"{channel}_{date_str}_{time_str}.txt"
    final_transcript_path = os.path.join(transcript_out_dir, transcript_file_name)
    
    # Temporary paths (remain largely the same)
    audio_out_dir = os.path.join(BASE_OUTPUT_PATH, "audio", channel, date_str)
    chunk_root_dir = os.path.join(BASE_OUTPUT_PATH, "chunks", channel, date_str)
    chunk_out_dir = os.path.join(chunk_root_dir, base_name) # Folder to delete

    print(f"[Worker {os.getpid()}] Starting: {channel}/{date_str}/{file_name}")
    
    result_data = {}
    
    try:
        # --- Step 1: Preprocess ---
        wav_file = preprocess_file(full_input_path, audio_out_dir)

        if not wav_file:
            raise Exception("Preprocessing failed: Could not create WAV file.")

        # --- Step 2: Chunk + Transcribe ---
        # 
        results = chunk_and_transcribe_batched(
            wav_file, asr_model, chunk_sec=15, batch_size=1, out_dir=chunk_root_dir
        )

        # --- Step 3: Save transcript ---
        # 🌟 CHANGE 2: Ensure the new nested directory is created
        os.makedirs(transcript_out_dir, exist_ok=True)
        
        full_transcript_text = ""
        with open(final_transcript_path, "w", encoding="utf-8") as f:
            for seg in results:
                start = f"{seg['start']:.2f}"
                end = f"{seg['end']:.2f}"
                line = f"{start} - {end}: {seg['text']}\n"
                f.write(line)
                full_transcript_text += seg['text'] + " "

        print(f"📝 Transcript saved: {final_transcript_path}")

        # Final successful result data
        result_data = {
            "status": "success",
            "file": file_name,
            "date": date_str,
            # Ensure the path reflects the new directory structure
            "transcript_file_path": os.path.abspath(final_transcript_path), 
            "transcript_text_preview": full_transcript_text[:200].strip() + "..." if len(full_transcript_text) > 200 else full_transcript_text.strip(),
            "total_segments": len(results)
        }
        
    except Exception as e:
        import traceback
        error_trace = traceback.format_exc()
        print(f"[Worker {os.getpid()}] ERROR processing {file_name}:\n{error_trace}")
        
        # Error result data
        result_data = {
            "status": "error", 
            "file": file_name, 
            "date": date_str, 
            "message": f"Transcription failed: {e}"
        }
    
    finally:
        # --- Step 4: GUARANTEED Chunk Folder Deletion ---
        utils.delete_folder(chunk_out_dir)
        
    return result_data

# -----------------------------------------------------------
# Flask Initialization and Routes (Modified to handle dynamic input)
# -----------------------------------------------------------

# ... (initialize_worker_pool and shutdown_worker_pool remain the same) ...
def initialize_worker_pool():
    global worker_pool
    if worker_pool is None:
        print(f"Initializing multiprocessing pool with {NUM_WORKERS} workers...")
        worker_pool = mp.Pool(
            processes=NUM_WORKERS, 
            initializer=worker_init, 
            initargs=(MODEL_PATH,)
        )
        print("✅ Worker pool ready.")


@app.route('/transcribe', methods=['POST'])
def submit_transcription_tasks():
    """
    API endpoint to accept:
    - channel (string OR list of strings)
    - optional dates (list or None)
    - optional times (list or None)
    and generate transcription tasks.
    """
    global worker_pool

    if worker_pool is None:
        return jsonify({
            "status": "error",
            "message": "Worker pool not initialized. Cannot process request."
        }), 503

    try:
        data = request.get_json()

        channel_input = data.get('channel')
        dates: Optional[List[str]] = data.get('dates')
        times: Optional[List[str]] = data.get('times')  # e.g. ["0900", "2200"]

        if not channel_input:
            return jsonify({
                "status": "error",
                "message": "Missing required field: 'channel'."
            }), 400

        # Normalize channel(s) → List[str]
        if isinstance(channel_input, str):
            channels = [channel_input]
        elif isinstance(channel_input, list):
            channels = [c for c in channel_input if isinstance(c, str)]
        else:
            return jsonify({
                "status": "error",
                "message": "'channel' must be a string or list of strings."
            }), 400

        if not channels:
            return jsonify({
                "status": "error",
                "message": "No valid channels provided."
            }), 400

    except Exception as e:
        return jsonify({
            "status": "error",
            "message": f"Invalid JSON format or data: {e}"
        }), 400

    tasks = []
    skipped_channels = []

    # --------------------------------------------------
    # Process each channel independently
    # --------------------------------------------------
    for channel in channels:
        channel_folder = os.path.join(BASE_INPUT_PATH, channel)

        if not os.path.exists(channel_folder):
            skipped_channels.append(channel)
            print(f"⚠️ Channel folder not found, skipping: {channel_folder}")
            continue

        all_dates = [
            d for d in os.listdir(channel_folder)
            if os.path.isdir(os.path.join(channel_folder, d))
        ]

        if dates:
            target_dates = [d for d in dates if d in all_dates]
        else:
            target_dates = all_dates

        if not target_dates:
            print(f"⚠️ No valid date folders for channel: {channel}")
            continue

        for date_str in target_dates:
            date_folder = os.path.join(channel_folder, date_str)

            all_files_in_date = [
                f for f in os.listdir(date_folder)
                if f.lower().endswith(VALID_EXTS)
            ]

            # Filter by time prefix
            if times:
                files_to_process = [
                    f for f in all_files_in_date
                    if os.path.splitext(f)[0].split('.')[0] in times
                ]
            else:
                files_to_process = all_files_in_date

            for file_name in files_to_process:
                full_input_path = os.path.join(date_folder, file_name)

                if os.path.exists(full_input_path):
                    tasks.append({
                        "channel": channel,
                        "date": date_str,
                        "file": file_name,
                        "full_input_path": full_input_path
                    })
                else:
                    print(f"⚠️ Path missing (skipping): {full_input_path}")

    # --------------------------------------------------
    # Final validation
    # --------------------------------------------------
    if not tasks:
        return jsonify({
            "status": "warning",
            "message": "No valid and existing files found for the provided filters.",
            "channels_requested": channels,
            "channels_skipped": skipped_channels
        }), 200

    print(
        f"\nSubmitting {len(tasks)} files "
        f"across {len(channels)} channel(s) "
        f"to the worker pool..."
    )

    # --------------------------------------------------
    # Parallel execution
    # --------------------------------------------------
    results_iterator = worker_pool.imap_unordered(
        run_transcription_pipeline,
        tasks
    )
    final_results = list(results_iterator)

    return jsonify({
        "status": "batch_complete",
        "message": (
            f"Successfully processed {len(final_results)} tasks "
            f"using {NUM_WORKERS} parallel workers."
        ),
        "channels_requested": channels,
        "channels_skipped": skipped_channels,
        "tasks_submitted": len(tasks),
        "results": final_results
    })


if __name__ == '__main__':
    initialize_worker_pool()
    app.run(debug=False, host='0.0.0.0', port=5001)
