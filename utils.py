# import os
# import torch
# import shutil
# import subprocess
# import torchaudio
# from pydub import AudioSegment 
# import nemo.collections.asr as nemo_asr
# from typing import List, Dict, Any, Optional

# # -------------------------------
# # Supported file extensions
# # -------------------------------
# VIDEO_EXTS = (".mp4", ".mkv", ".avi", ".mov", ".flv", ".wmv", ".m4v", ".mpeg", ".ts")
# AUDIO_EXTS = (".wav", ".mp3", ".aac", ".ogg", ".flac", ".wma", ".m4a")
# VALID_EXTS = VIDEO_EXTS + AUDIO_EXTS

# # -------------------------------
# # STEP 1: Audio Preprocessing
# # -------------------------------

# def preprocess_file(input_path: str, out_dir: str) -> Optional[str]:
#     """
#     Converts video/audio to 16kHz Mono WAV (PCM 16-bit).
#     NeMo models perform best with this specific format.
#     """
#     os.makedirs(out_dir, exist_ok=True)
#     base_name = os.path.splitext(os.path.basename(input_path))[0]
#     output_wav = os.path.join(out_dir, f"{base_name}.wav")

#     # Use ffmpeg for robust conversion
#     command = [
#         "ffmpeg", "-y",
#         "-i", input_path,
#         "-vn",           # Disable video
#         "-ac", "1",      # Mono
#         "-ar", "16000",  # 16 kHz
#         "-acodec", "pcm_s16le", # 16-bit PCM
#         output_wav
#     ]

#     try:
#         subprocess.run(command, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
#         return output_wav
#     except Exception as e:
#         print(f"❌ FFmpeg error on {input_path}: {e}")
#         return None

# # -------------------------------
# # STEP 2: Chunking & Transcription
# # -------------------------------

# def chunk_and_transcribe_batched(
#     path: str, 
#     model: nemo_asr.models.EncDecCTCModel, 
#     language_id: str = 'hi', 
#     chunk_sec: int = 15,
#     batch_size: int = 1, 
#     out_dir: str = "chunks"
# ) -> List[Dict[str, Any]]:
#     """
#     Splits audio into chunks and transcribes them using the provided language model.
#     """
#     audio = AudioSegment.from_file(path)
#     duration_ms = len(audio)
#     chunk_ms = chunk_sec * 1000
    
#     base_name = os.path.splitext(os.path.basename(path))[0]
#     temp_chunk_dir = os.path.join(out_dir, base_name)
#     os.makedirs(temp_chunk_dir, exist_ok=True)

#     segments = []
#     batch_paths = []
#     batch_metadata = []

#     for i, start_ms in enumerate(range(0, duration_ms, chunk_ms)):
#         end_ms = min(start_ms + chunk_ms, duration_ms)
#         chunk = audio[start_ms:end_ms]
        
#         chunk_name = f"chunk_{i:04d}.wav"
#         chunk_path = os.path.join(temp_chunk_dir, chunk_name)
#         chunk.export(chunk_path, format="wav")
        
#         batch_paths.append(chunk_path)
#         batch_metadata.append({
#             "start": start_ms / 1000.0,
#             "end": end_ms / 1000.0
#         })

#         # Process when batch is full or it's the last chunk
#         if len(batch_paths) == batch_size or end_ms == duration_ms:
#             # transcription call with language_id
#             try:
#                 # Use language_id for multilingual/specific models
#                 hypos = model.transcribe(batch_paths, language_id=language_id, return_hypotheses=True)
                
#                 # Handle hypothesis object (extract text)
#                 if isinstance(hypos, tuple): hypos = hypos[0]
                
#                 for idx, hypo in enumerate(hypos):
#                     text = hypo.text if hasattr(hypo, 'text') else str(hypo)
#                     segments.append({
#                         "start": batch_metadata[idx]['start'],
#                         "end": batch_metadata[idx]['end'],
#                         "text": text.strip()
#                     })
#             except Exception as e:
#                 print(f"Transcription error in chunk: {e}")
            
#             batch_paths = []
#             batch_metadata = []

#     # Post-processing: Merge very short segments or empty ones
#     final_results = []
#     for current_seg in segments:
#         if not current_seg['text']: continue
        
#         if final_results and (current_seg['start'] - final_results[-1]['end'] < 0.1):
#             # If segments are nearly touching, you could merge them here
#             final_results.append(current_seg)
#         else:
#             final_results.append(current_seg)

#     return final_results

# # -------------------------------
# # STEP 3: File Management
# # -------------------------------

# def delete_folder(path: str):
#     """Safely deletes a directory and its contents."""
#     if os.path.exists(path):
#         try:
#             shutil.rmtree(path)
#         except Exception as e:
#             print(f"Error deleting {path}: {e}")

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