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

# VIDEO_EXTS = (".mp4", ".mkv", ".avi", ".mov",".flv", ".wmv", ".m4v", ".mpeg", ".ts")
# AUDIO_EXTS = (".wav", ".mp3", ".aac",".ogg", ".flac", ".wma", ".m4a")

# VALID_EXTS = VIDEO_EXTS + AUDIO_EXTS


# def video_to_audio(input_file: str, output_file: str):
#     """
#     Convert video to a small mono WAV at 16 kHz without increasing file size.
#     Uses PCM 16-bit WAV + highest compression.
#     """
#     # command = [
#     #     "ffmpeg",
#     #     "-i", input_file,
#     #     "-vn",
#     #     "-ac", "1",                 # mono
#     #     "-ar", "16000",            # 16 kHz (best for ASR)
#     #     "-sample_fmt", "s16",      # 16-bit PCM
#     #     "-compression_level", "12",# highest WAV compression
#     #     output_file,
#     #     "-y"
#     # ]
#     command = [
#         "ffmpeg", "-y",
#         "-i", input_file,
#         "-vn", "-ac", "1",
#         "-ar", "16000",
#         "-sample_fmt", "s16",
#         output_file
#     ]
#     subprocess.run(command, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)


# def audio_to_wav(input_file: str, output_file: str):
#     """
#     Convert any audio file to small mono WAV for ASR without increasing size.
#     """
#     # command = [
#     #     "ffmpeg",
#     #     "-i", input_file,
#     #     "-ac", "1",                 # mono
#     #     "-ar", "16000",            # 16 kHz ASR standard
#     #     "-sample_fmt", "s16",
#     #     "-compression_level", "12",
#     #     output_file,
#     #     "-y"
#     # ]
#     command = [
#         "ffmpeg", "-y",
#         "-i", input_file,
#         "-vn", "-ac", "1",
#         "-ar", "16000",
#         "-sample_fmt", "s16",
#         output_file
#     ]
#     subprocess.run(command, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)


# # def preprocess_file(input_file: str, output_folder: str) -> Optional[str]:
# #     """
# #     Preprocess input file → 16kHz mono WAV.
# #     - Uses global VIDEO_EXTS and AUDIO_EXTS
# #     - Skips conversion if already processed
# #     - Avoids unnecessary re-encoding
# #     """
# #     os.makedirs(output_folder, exist_ok=True)

# #     if not os.path.isfile(input_file):
# #         print(f"❌ File not found: {input_file}")
# #         return None

# #     base_name = os.path.splitext(os.path.basename(input_file))[0]
# #     output_file = os.path.join(output_folder, f"{base_name}.wav")

# #     # Skip if already processed
# #     if os.path.exists(output_file):
# #         print(f"⏭️ Already processed, skipping: {output_file}")
# #         return output_file

# #     ext = os.path.splitext(input_file)[1].lower()

# #     try:
# #         # -----------------------
# #         # CASE 1: VIDEO FILE
# #         # -----------------------
# #         if ext in VIDEO_EXTS:
# #             print(f"🎥 Converting video → audio: {input_file}")
# #             video_to_audio(input_file, output_file)

# #         # -----------------------
# #         # CASE 2: AUDIO FILE
# #         # -----------------------
# #         elif ext in AUDIO_EXTS:
# #             print(f"🎧 Processing audio: {input_file}")

# #             if ext == ".wav":
# #                 # Validate WAV before copying
# #                 waveform, sample_rate = torchaudio.load(input_file)
# #                 channels = waveform.shape[0]

# #                 if sample_rate == 16000 and channels == 1:
# #                     print("✅ Audio already 16kHz mono WAV — copying without re-encoding")
# #                     shutil.copyfile(input_file, output_file)
# #                 else:
# #                     print("🔄 Normalizing WAV → 16kHz mono")
# #                     audio_to_wav(input_file, output_file)
# #             else:
# #                 # Non-WAV audio → convert
# #                 audio_to_wav(input_file, output_file)

# #         # -----------------------
# #         # UNSUPPORTED FORMAT
# #         # -----------------------
# #         else:
# #             print(f"⚠️ Unsupported format: {input_file}")
# #             return None

# #         # Final verification
# #         if not os.path.exists(output_file):
# #             raise RuntimeError("Output WAV was not created")

# #         print(f"✅ Preprocessed audio saved: {output_file}")
# #         return output_file

# #     except subprocess.CalledProcessError as e:
# #         print(f"❌ FFmpeg error processing {input_file}")
# #         print(e.stderr.decode(errors="ignore") if e.stderr else "")
# #     except Exception as e:
# #         print(f"❌ Failed to process {input_file}: {e}")

# #     # Cleanup on failure
# #     if os.path.exists(output_file):
# #         os.remove(output_file)

# #     return None

# def preprocess_file(input_file: str, output_folder: str) -> Optional[str]:
#     """
#     Preprocess input file → 16kHz mono WAV.
#     - Skips conversion if WAV already exists
#     - Validates existing WAV (16kHz, mono)
#     - Converts video/audio only when required
#     - Safe for repeated calls (idempotent)
#     """

#     os.makedirs(output_folder, exist_ok=True)

#     if not os.path.isfile(input_file):
#         print(f"❌ File not found: {input_file}")
#         return None

#     base_name = os.path.splitext(os.path.basename(input_file))[0]
#     output_file = os.path.join(output_folder, f"{base_name}.wav")
#     ext = os.path.splitext(input_file)[1].lower()

#     # --------------------------------------------------
#     # STEP 0: Skip if valid WAV already exists
#     # --------------------------------------------------
#     if os.path.isfile(output_file):
#         try:
#             waveform, sample_rate = torchaudio.load(output_file)
#             channels = waveform.shape[0]

#             if sample_rate == 16000 and channels == 1:
#                 print(f"⏭️ Valid WAV already exists, skipping: {output_file}")
#                 return output_file
#             else:
#                 print("⚠️ Existing WAV invalid (wrong format), reconverting...")
#         except Exception:
#             print("⚠️ Existing WAV unreadable, reconverting...")

#     try:
#         # --------------------------------------------------
#         # CASE 1: VIDEO FILE
#         # --------------------------------------------------
#         if ext in VIDEO_EXTS:
#             print(f"🎥 Converting video → WAV: {input_file}")
#             video_to_audio(input_file, output_file)

#         # --------------------------------------------------
#         # CASE 2: AUDIO FILE
#         # --------------------------------------------------
#         elif ext in AUDIO_EXTS:
#             print(f"🎧 Processing audio: {input_file}")

#             if ext == ".wav":
#                 # Validate WAV before copying
#                 waveform, sample_rate = torchaudio.load(input_file)
#                 channels = waveform.shape[0]

#                 if sample_rate == 16000 and channels == 1:
#                     print("✅ Input WAV already 16kHz mono — copying directly")
#                     shutil.copyfile(input_file, output_file)
#                 else:
#                     print("🔄 Normalizing WAV → 16kHz mono")
#                     audio_to_wav(input_file, output_file)
#             else:
#                 # Non-WAV audio → convert
#                 audio_to_wav(input_file, output_file)

#         # --------------------------------------------------
#         # UNSUPPORTED FORMAT
#         # --------------------------------------------------
#         else:
#             print(f"⚠️ Unsupported format: {input_file}")
#             return None

#         # --------------------------------------------------
#         # Final Verification
#         # --------------------------------------------------
#         if not os.path.isfile(output_file):
#             raise RuntimeError("WAV output was not created")

#         waveform, sr = torchaudio.load(output_file)
#         if sr != 16000 or waveform.shape[0] != 1:
#             raise RuntimeError("Generated WAV is not 16kHz mono")

#         print(f"✅ Preprocessed WAV ready: {output_file}")
#         return output_file

#     except subprocess.CalledProcessError as e:
#         print(f"❌ FFmpeg failed for {input_file}")
#         print(e.stderr.decode(errors="ignore") if e.stderr else "")

#     except Exception as e:
#         print(f"❌ Failed to process {input_file}: {e}")

#     # --------------------------------------------------
#     # Cleanup on failure
#     # --------------------------------------------------
#     if os.path.exists(output_file):
#         os.remove(output_file)

#     return None


# def split_audio(file_path: str, chunk_length_ms: int = 15 * 1000, target_formats=None):
#     """
#     Split audio into chunks with size-efficient settings:
#     - Mono (1 channel)
#     - 16 kHz sample rate
#     - 16-bit PCM WAV with compression level 12 (smallest lossless WAV)
    
#     The default chunk length is 15 seconds (15,000 ms).

#     Args:
#         file_path (str): Path to the input audio file.
#         chunk_length_ms (int): Length of each chunk in milliseconds (default: 15000ms).
#         target_formats (list): List of output formats ('wav' or 'mp3').

#     Returns:
#         dict: A dictionary where keys are the output formats (e.g., 'wav') and 
#               values are a list of paths to the generated chunk files.
#     """

#     if not os.path.isfile(file_path):
#         raise FileNotFoundError(f"File not found: {file_path}")

#     base_name = os.path.splitext(os.path.basename(file_path))[0]
#     ext = os.path.splitext(file_path)[1].replace('.', '').lower()

#     if ext not in ("wav", "mp3", "aac", "m4a", "flac", "ogg"):
#         raise ValueError(f"Unsupported format for split_audio(): {ext}")

#     if target_formats is None:
#         target_formats = ["wav"]

#     # Load file (pydub auto-detects best decoder)
#     audio = AudioSegment.from_file(file_path)
#     audio_length = len(audio)
#     result = {}

#     # Normalize audio BEFORE splitting (mono + 16 kHz)
#     audio = audio.set_channels(1)           # mono
#     audio = audio.set_frame_rate(16000)     # 16 kHz

#     # Ensure 16-bit PCM WAV-friendly conversion
#     audio = audio.set_sample_width(2)       # 16-bit

#     for fmt in target_formats:
#         if fmt not in ("wav", "mp3"):
#             raise ValueError("target_formats must be 'wav' or 'mp3'")

#         chunks_dir = os.path.join(os.path.dirname(file_path), f"chunks_{fmt}")
#         os.makedirs(chunks_dir, exist_ok=True)

#         # If whole audio < chunk size → export directly
#         if audio_length <= chunk_length_ms:
#             out_path = os.path.join(chunks_dir, f"{base_name}.{fmt}")

#             if fmt == "wav":
#                 audio.export(out_path, format="wav")
#             else:
#                 audio.export(out_path, format="mp3", bitrate="48k")  # safe minimal mp3

#             result[fmt] = [out_path]
#             continue

#         # Otherwise split into chunks
#         paths = []
#         for i in range(0, audio_length, chunk_length_ms):
#             chunk = audio[i:i + chunk_length_ms]
#             name = f"{base_name}_part{i // chunk_length_ms + 1}.{fmt}"
#             path = os.path.join(chunks_dir, name)

#             if fmt == "wav":
#                 chunk.export(path, format="wav")
#             else:
#                 chunk.export(path, format="mp3", bitrate="48k")

#             paths.append(path)

#         result[fmt] = paths

#     return result

# # -------------------------------
# # STEP 2: Chunk + Transcribe
# # -------------------------------

# def chunk_and_transcribe_batched(
#     path: str, 
#     model: nemo_asr.models.EncDecCTCModel, 
#     chunk_sec: int = 30, # Max length for each chunk
#     batch_size: int = 4, 
#     out_dir: str = "chunks"
#     ) -> List[Dict[str, Any]]:
    

#     """Split audio into chunks using pydub, transcribe with timestamps, return results."""
#     base_name = os.path.splitext(os.path.basename(path))[0]
    

#     temp_chunk_dir = os.path.join(out_dir, base_name)
#     os.makedirs(temp_chunk_dir, exist_ok=True)
    
#     chunk_length_ms = chunk_sec * 1000 # Convert chunk_sec to ms

#     # 1. Chunking using the split_audio function
#     print(f"✂️ Splitting audio into {chunk_sec} second chunks...")
    
#     # --- File Management for split_audio ---
#     temp_main_audio_path = os.path.join(temp_chunk_dir, os.path.basename(path))
#     shutil.copyfile(path, temp_main_audio_path)
    
#     split_results = split_audio(
#         file_path=temp_main_audio_path, 
#         chunk_length_ms=chunk_length_ms, 
#         target_formats=["wav"]
#     )
#     # The actual chunk files are inside 'chunks_wav' relative to the copied file
#     chunk_paths = split_results.get("wav", [])

#     if not chunk_paths:
#         print("❌ No audio chunks were generated. Aborting transcription.")
#         return []

#     # 2. Prepare offsets and durations based on chunking parameters
#     offsets, chunk_durations = [], []
#     current_offset = 0.0
#     for chunk_path in chunk_paths:
#         # Since pydub chunking is based on length, we assume all but the last are full length
#         # For more robustness, one could load the chunk via torchaudio to get its exact duration
#         try:
#             waveform, sr = torchaudio.load(chunk_path)
#             duration = waveform.shape[1] / sr
#         except Exception:
#             # Fallback assumption based on requested chunk size
#             duration = chunk_sec
        
#         offsets.append(current_offset)
#         chunk_durations.append(duration)
#         current_offset += duration

#     results = []

#     # 3. Batch Transcription
#     print(f"⚡ Starting batched transcription of {len(chunk_paths)} chunks...")
#     for b in range(0, len(chunk_paths), batch_size):
#         batch_paths = chunk_paths[b : b + batch_size]
#         batch_offsets = offsets[b : b + batch_size]
#         batch_durations = chunk_durations[b : b + batch_size]
        
#         # Ensure model is ready for inference
#         model.eval()
#         # NeMo Model Transcription Call
#         hypos = model.transcribe(batch_paths, language_id='hi', return_hypotheses=True)

#         for hyp, offset, duration in zip(hypos, batch_offsets, batch_durations):
#             out = hyp[0]
#             txt = getattr(out, "text", str(out))
#             results.append({
#                 "text": txt.strip(),
#                 "start": offset,
#                 "end": offset + duration
#             })

#     # 4. Post-processing to remove repetition (Repetitive sentence fix)
#     final_results = []
#     for i, current_seg in enumerate(results):
#         if not current_seg['text']:
#             # Skip empty segments unless they are the *only* thing found
#             continue 

#         if i == 0 or not final_results:
#             final_results.append(current_seg)
#             continue
        
#         previous_seg = final_results[-1]
        
#         # Check if the text is identical (ignoring case/whitespace)
#         if current_seg['text'].lower() == previous_seg['text'].lower():
#             # Merge: extend the end time of the previous segment to the current segment's end
#             previous_seg['end'] = current_seg['end']
#         else:
#             final_results.append(current_seg)
            
#     # Clean up the temporary chunk folder
#     delete_folder(temp_chunk_dir)

#     return final_results


# # -------------------------------
# # STEP 3: Save Transcript
# # -------------------------------

# def save_transcript(
#     results: List[Dict[str, Any]], 
#     input_path: str, 
#     out_dir: str
# ) -> tuple[str, str]:
#     """Saves the transcribed segments to a TXT file and returns the full text."""
#     os.makedirs(out_dir, exist_ok=True)
#     base_name = os.path.splitext(os.path.basename(input_path))[0]
#     txt_path = os.path.join(out_dir, f"{base_name}.txt")

#     full_transcript_text = ""
#     with open(txt_path, "w", encoding="utf-8") as f:
#         for seg in results:
#             start = f"{seg['start']:.2f}"
#             end = f"{seg['end']:.2f}"
#             line = f"{start} - {end}: {seg['text']}\n"
#             f.write(line)
#             full_transcript_text += seg['text'] + " "

#     print(f"📝 Transcript saved: {txt_path}")
#     return txt_path, full_transcript_text.strip()

# # -------------------------------
# # STEP 4: File Management
# # -------------------------------

# def delete_folder(path: str):
#     """Delete folder safely."""
#     try:
#         if os.path.exists(path):
#             shutil.rmtree(path)
#             print(f"🧹 Deleted folder: {path}")
#     except Exception as e:
#         print(f"⚠️ Failed to delete folder {path}: {e}")


# utils.py
import os
import torch
import shutil
import subprocess
import torchaudio
from pydub import AudioSegment 
import nemo.collections.asr as nemo_asr
from typing import List, Dict, Any, Optional

# -------------------------------
# Supported file extensions
# -------------------------------
VIDEO_EXTS = (".mp4", ".mkv", ".avi", ".mov", ".flv", ".wmv", ".m4v", ".mpeg", ".ts")
AUDIO_EXTS = (".wav", ".mp3", ".aac", ".ogg", ".flac", ".wma", ".m4a")
VALID_EXTS = VIDEO_EXTS + AUDIO_EXTS

# -------------------------------
# STEP 1: Audio Preprocessing
# -------------------------------

def preprocess_file(input_path: str, out_dir: str) -> Optional[str]:
    """
    Converts video/audio to 16kHz Mono WAV (PCM 16-bit).
    NeMo models perform best with this specific format.
    """
    os.makedirs(out_dir, exist_ok=True)
    base_name = os.path.splitext(os.path.basename(input_path))[0]
    output_wav = os.path.join(out_dir, f"{base_name}.wav")

    # Use ffmpeg for robust conversion
    command = [
        "ffmpeg", "-y",
        "-i", input_path,
        "-vn",           # Disable video
        "-ac", "1",      # Mono
        "-ar", "16000",  # 16 kHz
        "-acodec", "pcm_s16le", # 16-bit PCM
        output_wav
    ]

    try:
        subprocess.run(command, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        return output_wav
    except Exception as e:
        print(f"❌ FFmpeg error on {input_path}: {e}")
        return None

# -------------------------------
# STEP 2: Chunking & Transcription
# -------------------------------

def chunk_and_transcribe_batched(
    path: str, 
    model: nemo_asr.models.EncDecCTCModel, 
    language_id: str = 'hi', 
    chunk_sec: int = 15,
    batch_size: int = 1, 
    out_dir: str = "chunks"
) -> List[Dict[str, Any]]:
    """
    Splits audio into chunks and transcribes them using the provided language model.
    """
    audio = AudioSegment.from_file(path)
    duration_ms = len(audio)
    chunk_ms = chunk_sec * 1000
    
    base_name = os.path.splitext(os.path.basename(path))[0]
    temp_chunk_dir = os.path.join(out_dir, base_name)
    os.makedirs(temp_chunk_dir, exist_ok=True)

    segments = []
    batch_paths = []
    batch_metadata = []

    for i, start_ms in enumerate(range(0, duration_ms, chunk_ms)):
        end_ms = min(start_ms + chunk_ms, duration_ms)
        chunk = audio[start_ms:end_ms]
        
        chunk_name = f"chunk_{i:04d}.wav"
        chunk_path = os.path.join(temp_chunk_dir, chunk_name)
        chunk.export(chunk_path, format="wav")
        
        batch_paths.append(chunk_path)
        batch_metadata.append({
            "start": start_ms / 1000.0,
            "end": end_ms / 1000.0
        })

        # Process when batch is full or it's the last chunk
        if len(batch_paths) == batch_size or end_ms == duration_ms:
            # transcription call with language_id
            try:
                # Use language_id for multilingual/specific models
                hypos = model.transcribe(batch_paths, language_id=language_id, return_hypotheses=True)
                
                # Handle hypothesis object (extract text)
                if isinstance(hypos, tuple): hypos = hypos[0]
                
                for idx, hypo in enumerate(hypos):
                    text = hypo.text if hasattr(hypo, 'text') else str(hypo)
                    segments.append({
                        "start": batch_metadata[idx]['start'],
                        "end": batch_metadata[idx]['end'],
                        "text": text.strip()
                    })
            except Exception as e:
                print(f"Transcription error in chunk: {e}")
            
            batch_paths = []
            batch_metadata = []

    # Post-processing: Merge very short segments or empty ones
    final_results = []
    for current_seg in segments:
        if not current_seg['text']: continue
        
        if final_results and (current_seg['start'] - final_results[-1]['end'] < 0.1):
            # If segments are nearly touching, you could merge them here
            final_results.append(current_seg)
        else:
            final_results.append(current_seg)

    return final_results

# -------------------------------
# STEP 3: File Management
# -------------------------------

def delete_folder(path: str):
    """Safely deletes a directory and its contents."""
    if os.path.exists(path):
        try:
            shutil.rmtree(path)
        except Exception as e:
            print(f"Error deleting {path}: {e}")