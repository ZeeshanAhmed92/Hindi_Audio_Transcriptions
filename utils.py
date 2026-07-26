# import os
# import torch
# import shutil
# import requests
# import subprocess
# from pydub import AudioSegment
# import nemo.collections.asr as nemo_asr
# from typing import List, Dict, Any, Optional

# # English is transcribed by the Parakeet microservice (english_asr_service/,
# # its own venv on :5006): the TDT v2/v3 checkpoints need NeMo >= 2.2, which
# # the AI4Bharat fork this venv is pinned to cannot load.
# ENGLISH_ASR_URL = os.environ.get("ENGLISH_ASR_URL", "http://127.0.0.1:5006").rstrip("/")

# VIDEO_EXTS = (".mp4", ".mkv", ".avi", ".mov", ".flv", ".wmv", ".m4v", ".mpeg", ".ts")
# AUDIO_EXTS = (".wav", ".mp3", ".aac", ".ogg", ".flac", ".wma", ".m4a")
# VALID_EXTS = VIDEO_EXTS + AUDIO_EXTS


# def _longest_suffix_prefix_word_overlap(prev_text: str, curr_text: str) -> int:
#     """How many leading words of curr_text match the trailing words of prev_text."""
#     prev_w = prev_text.split()
#     curr_w = curr_text.split()
#     max_n = min(len(prev_w), len(curr_w))
#     for n in range(max_n, 0, -1):
#         if prev_w[-n:] == curr_w[:n]:
#             return n
#     return 0


# def _merge_chunk_text(accumulated: str, curr_raw: str) -> tuple[str, str]:
#     """
#     Returns (new_accumulated, incremental_text) where incremental is the part of
#     curr_raw that does not repeat the overlap already present at the end of accumulated.
#     """
#     curr = curr_raw.strip()
#     if not accumulated:
#         return curr, curr
#     if not curr:
#         return accumulated, ""
#     n = _longest_suffix_prefix_word_overlap(accumulated, curr)
#     curr_w = curr.split()
#     incremental_w = curr_w[n:]
#     incremental = " ".join(incremental_w).strip()
#     if not incremental:
#         return accumulated, ""
#     sep = "" if accumulated[-1:] in " \n\t" else " "
#     return accumulated + sep + incremental, incremental


# def preprocess_file(input_path: str, out_dir: str) -> Optional[str]:
#     os.makedirs(out_dir, exist_ok=True)
#     base_name = os.path.splitext(os.path.basename(input_path))[0]
#     output_wav = os.path.join(out_dir, f"{base_name}.wav")

#     command = [
#         "ffmpeg", "-y", "-i", input_path,
#         "-vn", "-ac", "1", "-ar", "16000", "-acodec", "pcm_s16le", 
#         output_wav
#     ]
#     try:
#         subprocess.run(command, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
#         return output_wav
#     except Exception as e:
#         print(f"❌ FFmpeg error: {e}")
#         return None

# def chunk_and_transcribe_batched(
#     path: str, 
#     model: nemo_asr.models.EncDecCTCModel, 
#     language_id: str, 
#     job_id: str,
#     cancelled_jobs: list, # Pass the shared cancel list here
#     chunk_sec: int = 30,
#     overlap_sec: int = 5,
#     out_dir: str = "chunks"
# ) -> List[Dict[str, Any]]:
    
#     audio = AudioSegment.from_file(path)
#     duration_ms = len(audio)
#     chunk_ms = chunk_sec * 1000
#     step_ms = max(chunk_ms - overlap_sec * 1000, 1)

#     base_name = os.path.splitext(os.path.basename(path))[0]
#     temp_chunk_dir = os.path.join(out_dir, base_name)
#     os.makedirs(temp_chunk_dir, exist_ok=True)

#     segments: List[Dict[str, Any]] = []
#     accumulated_text = ""
#     start_ms = 0
#     i = 0

#     while start_ms < duration_ms:
#         # --- CRITICAL: Check if job was cancelled during transcription ---
#         if job_id in cancelled_jobs:
#             print(f"🛑 Job {job_id} cancelled. Stopping transcription mid-file.")
#             return segments 

#         end_ms = min(start_ms + chunk_ms, duration_ms)
#         if end_ms - start_ms < 500:
#             # A few-ms tail chunk crashes the acoustic model's conv padding
#             # and carries no usable speech — skip it.
#             break
#         chunk = audio[start_ms:end_ms]
#         chunk_path = os.path.join(temp_chunk_dir, f"chunk_{i:04d}.wav")
#         chunk.export(chunk_path, format="wav")
        
#         try:
#             # Transcribe single chunk
#             hypos = model.transcribe([chunk_path], language_id=language_id, return_hypotheses=True)
#             if isinstance(hypos, tuple): hypos = hypos[0]
            
#             raw = hypos[0].text if hasattr(hypos[0], 'text') else str(hypos[0])
#             raw = raw.strip()
#             accumulated_text, text_out = _merge_chunk_text(accumulated_text, raw)
#             segments.append({
#                 "start": start_ms / 1000.0,
#                 "end": end_ms / 1000.0,
#                 "text": text_out
#             })
#         except Exception as e:
#             print(f"Error in chunk {i}: {e}")
        
#         if os.path.exists(chunk_path):
#             os.remove(chunk_path)

#         start_ms += step_ms
#         i += 1

#     return segments

# def transcribe_english_remote(
#     path: str,
#     chunk_sec: int = 30,
#     overlap_sec: int = 5,
# ) -> List[Dict[str, Any]]:
#     """Offload one file to the English ASR service. Same segment schema and
#     chunk/overlap semantics as chunk_and_transcribe_batched. Raises on any
#     service failure so callers hit their normal error path (slot retry /
#     file_status=error) instead of storing an empty transcript.

#     No mid-file cancellation: the service call is atomic per file. At the
#     5-minute recorder slot size that costs at most one slot of extra work."""
#     r = requests.post(
#         f"{ENGLISH_ASR_URL}/transcribe",
#         json={"path": os.path.abspath(path),
#               "chunk_sec": chunk_sec, "overlap_sec": overlap_sec},
#         timeout=int(os.environ.get("ENGLISH_ASR_TIMEOUT", "1800")))
#     r.raise_for_status()
#     data = r.json()
#     if "segments" not in data:
#         raise RuntimeError(f"english ASR service error: {data.get('error', data)}")
#     return data["segments"]


# def delete_folder(path: str):
#     if os.path.exists(path):
#         try:
#             shutil.rmtree(path)
#         except:
#             pass

import os
import difflib
import torch
import shutil
import subprocess
from pydub import AudioSegment
from omegaconf import OmegaConf
import nemo.collections.asr as nemo_asr
from typing import List, Dict, Any, Optional

VIDEO_EXTS = (".mp4", ".mkv", ".avi", ".mov", ".flv", ".wmv", ".m4v", ".mpeg", ".ts")
AUDIO_EXTS = (".wav", ".mp3", ".aac", ".ogg", ".flac", ".wma", ".m4a")
VALID_EXTS = VIDEO_EXTS + AUDIO_EXTS


def _overlap_char_cutoff(
    prev_text: str, curr_text: str, max_chars: int = 200,
    min_match: int = 10, max_gap: int = 25, min_block: int = 5, prev_end_gap: int = 30,
) -> int:
    """
    Returns how many leading characters of curr_text are a re-transcription of the tail of
    prev_text (the same overlapping audio, decoded independently in two adjacent chunks).

    Precisely aligns the two strings with difflib and walks the matching blocks that form
    the leading overlap of curr_text, cutting exactly where the duplicated run ends and new
    content begins. This replaces an earlier heuristic that accepted the longest word-boundary
    prefix of curr_text clearing a fixed similarity threshold: that over-trimmed, because a cut
    running one or two words PAST the true overlap still scored "similar enough", so genuinely
    new words sitting right after the duplicated region (e.g. "यानी बड़े", "भारतीय") were
    silently dropped at every boundary. Aligning to the real matching blocks removes that guess.

    The overlap is a suffix of prev_text re-transcribed as a prefix of curr_text, so the aligned
    region must be anchored at the start of curr_head. ASR decodes the same audio slightly
    differently between chunks (e.g. "पर्सेट" vs "पर्सेंट"), producing short mismatched runs
    inside the overlap; small gaps are tolerated, but the first LARGE gap (`max_gap`) marks the
    end of the duplicated audio — everything past it is new content and is kept. When the two
    chunks share no leading overlap (`matched < min_match`) nothing is trimmed.

    Only SUBSTANTIAL matching blocks (>= `min_block` chars) count as overlap. Short common words
    ("और", "की", "है") scatter-match all over the transcript, and a 2-char match landing inside
    genuinely-new content downstream would otherwise drag the cut past it and drop real words —
    the exact failure that made an earlier length-greedy version eat "भारतीय बाजारों". Real
    overlap runs are long and contiguous; the incidental noise is 1-3 chars, so the size filter
    cleanly separates them.

    Finally, the aligned region must reach near the END of prev_tail (`prev_end_gap`): a real overlap
    is prev's suffix, so a substantial match that stops mid-prev is a repeated phrase, not the
    boundary, and nothing is trimmed.

    Biased toward under-trimming: on ambiguity it keeps a little duplicate text rather than
    risk dropping real words, since a repeated phrase loses no information (and keyword search
    still matches) whereas a dropped word is gone for good.
    """
    prev_tail = prev_text[-max_chars:]
    curr_head = curr_text[:max_chars]
    if not prev_tail or not curr_head:
        return 0

    blocks = difflib.SequenceMatcher(None, prev_tail, curr_head, autojunk=False).get_matching_blocks()

    cutoff = 0
    matched = 0
    curr_end = 0  # end index in curr_head of the running aligned overlap region
    prev_end = 0  # end index in prev_tail of the running aligned overlap region
    for i, j, n in blocks:
        if n < min_block:
            continue             # too short to be real overlap -> incidental common-word match
        if cutoff == 0:
            if j > max_gap:
                break            # first substantial match isn't anchored at curr's start
        elif j - curr_end > max_gap:
            break                # large gap -> duplicated audio has ended, rest is new content
        curr_end = j + n
        cutoff = curr_end
        prev_end = i + n
        matched += n

    # A true overlap is prev_text's SUFFIX re-transcribed as curr_text's prefix, so the aligned
    # region must reach near the END of prev_tail. When it stops well short, the match landed on
    # a phrase repeated mid-transcript (e.g. an anchor saying "अगर देखे तो" twice) rather than the
    # chunk boundary — trimming there would delete genuinely-new content, so trim nothing instead.
    if matched < min_match or (len(prev_tail) - prev_end) > prev_end_gap:
        return 0

    # Snap forward to a word boundary so a partial overlap word is fully dropped rather than
    # left as a fragment glued onto the kept text.
    while cutoff < len(curr_text) and curr_text[cutoff] not in " \n\t":
        cutoff += 1
    return cutoff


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
    cutoff = _overlap_char_cutoff(accumulated, curr)
    incremental = curr[cutoff:].strip()
    if not incremental:
        return accumulated, ""
    sep = "" if accumulated[-1:] in " \n\t" else " "
    return accumulated + sep + incremental, incremental


def select_recording_files(d_path: str, times: Optional[list] = None) -> List[str]:
    """
    Lists recording files in d_path for the given time prefixes (or all, if None),
    picking one file per base name (e.g. "2100"). When both an audio and a video
    file exist for the same base name (e.g. "2100.wav" and "2100.ts"), the audio
    file is kept and the video file is skipped so it isn't re-transcribed twice.
    """
    picked: Dict[str, str] = {}
    for f in os.listdir(d_path):
        if not f.lower().endswith(VALID_EXTS):
            continue
        base = os.path.splitext(f)[0].split('.')[0]
        if times and not any(base.startswith(t) for t in times):
            continue
        is_audio = f.lower().endswith(AUDIO_EXTS)
        current = picked.get(base)
        if current is None or (is_audio and not current.lower().endswith(AUDIO_EXTS)):
            picked[base] = f
    return list(picked.values())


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
    chunk_sec: int = 20,
    overlap_sec: int = 7,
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

            if not raw:
                # Greedy RNNT can collapse into predicting blank for an entire chunk
                # (seen on acoustically unusual audio, e.g. phone-in callers) with no
                # way to self-correct mid-decode. CTC doesn't have this failure mode
                # (each frame is classified independently), so retry just this chunk
                # with CTC before giving up on it, then switch back to RNNT.
                model.change_decoding_strategy(OmegaConf.create({"strategy": "greedy"}), decoder_type="ctc")
                hypos = model.transcribe([chunk_path], language_id=language_id, return_hypotheses=True)
                if isinstance(hypos, tuple): hypos = hypos[0]
                raw = hypos[0].text if hasattr(hypos[0], 'text') else str(hypos[0])
                raw = raw.strip()
                model.change_decoding_strategy(
                    OmegaConf.create({"strategy": "greedy_batch"}), decoder_type="rnnt"
                )
                if raw:
                    print(f"[chunk {i}] RNNT returned empty, recovered via CTC fallback")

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

def delete_folder(path: str):
    if os.path.exists(path):
        try:
            shutil.rmtree(path)
        except:
            pass