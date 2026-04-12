import os
import torch
import shutil
import subprocess
from pydub import AudioSegment 
import nemo.collections.asr as nemo_asr
from typing import List, Dict, Any, Optional

VIDEO_EXTS = (".mp4", ".mkv", ".avi", ".mov", ".flv", ".wmv", ".m4v", ".mpeg", ".ts")
AUDIO_EXTS = (".wav", ".mp3", ".aac", ".ogg", ".flac", ".wma", ".m4a")
VALID_EXTS = VIDEO_EXTS + AUDIO_EXTS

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
    chunk_sec: int = 15,
    out_dir: str = "chunks"
) -> List[Dict[str, Any]]:
    
    audio = AudioSegment.from_file(path)
    duration_ms = len(audio)
    chunk_ms = chunk_sec * 1000
    
    base_name = os.path.splitext(os.path.basename(path))[0]
    temp_chunk_dir = os.path.join(out_dir, base_name)
    os.makedirs(temp_chunk_dir, exist_ok=True)

    segments = []
    
    for i, start_ms in enumerate(range(0, duration_ms, chunk_ms)):
        # --- CRITICAL: Check if job was cancelled during transcription ---
        if job_id in cancelled_jobs:
            print(f"🛑 Job {job_id} cancelled. Stopping transcription mid-file.")
            return segments 

        end_ms = min(start_ms + chunk_ms, duration_ms)
        chunk = audio[start_ms:end_ms]
        chunk_path = os.path.join(temp_chunk_dir, f"chunk_{i:04d}.wav")
        chunk.export(chunk_path, format="wav")
        
        try:
            # Transcribe single chunk
            hypos = model.transcribe([chunk_path], language_id=language_id, return_hypotheses=True)
            if isinstance(hypos, tuple): hypos = hypos[0]
            
            text = hypos[0].text if hasattr(hypos[0], 'text') else str(hypos[0])
            segments.append({
                "start": start_ms / 1000.0,
                "end": end_ms / 1000.0,
                "text": text.strip()
            })
        except Exception as e:
            print(f"Error in chunk {i}: {e}")
        
        if os.path.exists(chunk_path):
            os.remove(chunk_path)

    return segments

def delete_folder(path: str):
    if os.path.exists(path):
        try:
            shutil.rmtree(path)
        except:
            pass