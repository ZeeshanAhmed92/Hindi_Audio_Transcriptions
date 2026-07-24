import os
import torch
import shutil
import requests
import subprocess
from pydub import AudioSegment
import nemo.collections.asr as nemo_asr
from typing import List, Dict, Any, Optional

# English is transcribed by the Parakeet microservice (english_asr_service/,
# its own venv on :5006): the TDT v2/v3 checkpoints need NeMo >= 2.2, which
# the AI4Bharat fork this venv is pinned to cannot load.
ENGLISH_ASR_URL = os.environ.get("ENGLISH_ASR_URL", "http://127.0.0.1:5006").rstrip("/")

VIDEO_EXTS = (".mp4", ".mkv", ".avi", ".mov", ".flv", ".wmv", ".m4v", ".mpeg", ".ts")
AUDIO_EXTS = (".wav", ".mp3", ".aac", ".ogg", ".flac", ".wma", ".m4a")
VALID_EXTS = VIDEO_EXTS + AUDIO_EXTS


def _longest_suffix_prefix_word_overlap(prev_text: str, curr_text: str) -> int:
    """How many leading words of curr_text match the trailing words of prev_text."""
    prev_w = prev_text.split()
    curr_w = curr_text.split()
    max_n = min(len(prev_w), len(curr_w))
    for n in range(max_n, 0, -1):
        if prev_w[-n:] == curr_w[:n]:
            return n
    return 0


def _merge_chunk_text(accumulated: str, curr_raw: str) -> tuple[str, str]:
    """
    Returns (new_accumulated, incremental_text) where incremental is the part of
    curr_raw that does not repeat the overlap already present at the end of accumulated.
    """
    curr = curr_raw.strip()
    if not accumulated:
        return curr, curr
    if not curr:
        return accumulated, ""
    n = _longest_suffix_prefix_word_overlap(accumulated, curr)
    curr_w = curr.split()
    incremental_w = curr_w[n:]
    incremental = " ".join(incremental_w).strip()
    if not incremental:
        return accumulated, ""
    sep = "" if accumulated[-1:] in " \n\t" else " "
    return accumulated + sep + incremental, incremental


def preprocess_file(input_path: str, out_dir: str) -> Optional[str]:
    os.makedirs(out_dir, exist_ok=True)
    base_name = os.path.splitext(os.path.basename(input_path))[0]
    output_wav = os.path.join(out_dir, f"{base_name}.wav")

    command = [
        "ffmpeg", "-y", "-i", input_path,
        "-vn", "-ac", "1", "-ar", "16000", "-acodec", "pcm_s16le", 
        output_wav
    ]
    try:
        subprocess.run(command, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        return output_wav
    except Exception as e:
        print(f"❌ FFmpeg error: {e}")
        return None

def chunk_and_transcribe_batched(
    path: str, 
    model: nemo_asr.models.EncDecCTCModel, 
    language_id: str, 
    job_id: str,
    cancelled_jobs: list, # Pass the shared cancel list here
    chunk_sec: int = 30,
    overlap_sec: int = 5,
    out_dir: str = "chunks"
) -> List[Dict[str, Any]]:
    
    audio = AudioSegment.from_file(path)
    duration_ms = len(audio)
    chunk_ms = chunk_sec * 1000
    step_ms = max(chunk_ms - overlap_sec * 1000, 1)

    base_name = os.path.splitext(os.path.basename(path))[0]
    temp_chunk_dir = os.path.join(out_dir, base_name)
    os.makedirs(temp_chunk_dir, exist_ok=True)

    segments: List[Dict[str, Any]] = []
    accumulated_text = ""
    start_ms = 0
    i = 0

    while start_ms < duration_ms:
        # --- CRITICAL: Check if job was cancelled during transcription ---
        if job_id in cancelled_jobs:
            print(f"🛑 Job {job_id} cancelled. Stopping transcription mid-file.")
            return segments 

        end_ms = min(start_ms + chunk_ms, duration_ms)
        if end_ms - start_ms < 500:
            # A few-ms tail chunk crashes the acoustic model's conv padding
            # and carries no usable speech — skip it.
            break
        chunk = audio[start_ms:end_ms]
        chunk_path = os.path.join(temp_chunk_dir, f"chunk_{i:04d}.wav")
        chunk.export(chunk_path, format="wav")
        
        try:
            # Transcribe single chunk
            hypos = model.transcribe([chunk_path], language_id=language_id, return_hypotheses=True)
            if isinstance(hypos, tuple): hypos = hypos[0]
            
            raw = hypos[0].text if hasattr(hypos[0], 'text') else str(hypos[0])
            raw = raw.strip()
            accumulated_text, text_out = _merge_chunk_text(accumulated_text, raw)
            segments.append({
                "start": start_ms / 1000.0,
                "end": end_ms / 1000.0,
                "text": text_out
            })
        except Exception as e:
            print(f"Error in chunk {i}: {e}")
        
        if os.path.exists(chunk_path):
            os.remove(chunk_path)

        start_ms += step_ms
        i += 1

    return segments

def transcribe_english_remote(
    path: str,
    chunk_sec: int = 30,
    overlap_sec: int = 5,
) -> List[Dict[str, Any]]:
    """Offload one file to the English ASR service. Same segment schema and
    chunk/overlap semantics as chunk_and_transcribe_batched. Raises on any
    service failure so callers hit their normal error path (slot retry /
    file_status=error) instead of storing an empty transcript.

    No mid-file cancellation: the service call is atomic per file. At the
    5-minute recorder slot size that costs at most one slot of extra work."""
    r = requests.post(
        f"{ENGLISH_ASR_URL}/transcribe",
        json={"path": os.path.abspath(path),
              "chunk_sec": chunk_sec, "overlap_sec": overlap_sec},
        timeout=int(os.environ.get("ENGLISH_ASR_TIMEOUT", "1800")))
    r.raise_for_status()
    data = r.json()
    if "segments" not in data:
        raise RuntimeError(f"english ASR service error: {data.get('error', data)}")
    return data["segments"]


def delete_folder(path: str):
    if os.path.exists(path):
        try:
            shutil.rmtree(path)
        except:
            pass