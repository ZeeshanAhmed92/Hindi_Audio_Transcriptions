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
import time
import difflib
import torch
import shutil
import requests
import subprocess
import soundfile as sf
from pydub import AudioSegment
from omegaconf import OmegaConf
import nemo.collections.asr as nemo_asr
from typing import List, Dict, Any, Optional

# How chunks reach the model.
#   file — export each chunk to a wav and hand NeMo the path (original path)
#   mem  — read the frames ourselves and hand NeMo the samples, no temp files
# See _mem_feed_ok for why "mem" is bit-identical rather than merely similar.
ASR_FEED = os.environ.get("ASR_FEED", "file").lower()

# Chunks per model.transcribe call. Defaults to 1 — today's exact behaviour.
# Raising it is the biggest throughput lever on a single GPU, but it can shift
# wording slightly (see _batch_indices), so it stays opt-in until an A/B on
# real slots shows the transcripts and the keyword alerts both hold up.
ASR_BATCH = int(os.environ.get("ASR_BATCH", "1"))

# Chunk window and the overlap between consecutive windows. Decode cost scales
# with the number of windows, i.e. with 1/(chunk - overlap): at chunk 20 s,
# dropping the overlap 7 -> 5 s widens the step 13 -> 15 s and removes ~13% of
# the chunks (277 -> 240 on a 1-hour slot), so it is a real speed lever.
#
# It is not free. The overlap is the only context the merge has to stitch a
# word the window split in half, and 7 s was what stopped the boundary
# word-dropping the CTC-fallback work chased (see git log). 5 is a deliberate
# throughput choice: it trades boundary fidelity for speed, and a lost word is
# a lost keyword alert. Put this back to 7 first if alert recall regresses.
ASR_CHUNK_SEC = int(os.environ.get("ASR_CHUNK_SEC", "20"))
ASR_OVERLAP_SEC = int(os.environ.get("ASR_OVERLAP_SEC", "5"))

# English is transcribed by the Parakeet microservice (english_asr_service/,
# its own venv on :5006): the TDT v2/v3 checkpoints need NeMo >= 2.2, which
# the AI4Bharat fork this venv is pinned to cannot load.
ENGLISH_ASR_URL = os.environ.get("ENGLISH_ASR_URL", "http://127.0.0.1:5006").rstrip("/")
INDIC_ASR_URL   = os.environ.get("INDIC_ASR_URL", "http://127.0.0.1:5007").rstrip("/")
# Which engine transcribes the non-English languages. "indic" routes to the
# indic-transcribe service on :5007; "nemo" keeps the per-language
# IndicConformer checkpoints loaded inside the worker. Those .nemo files were
# deleted from ./Models on 2026-10-19 to free disk, so rolling back to "nemo"
# now means re-downloading them into ./Models first (see languages.py).
ASR_ENGINE      = os.environ.get("ASR_ENGINE", "indic").strip().lower()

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


def transcribe_english_remote(
    path: str,
    chunk_sec: int = 30,
    overlap_sec: int = 5,
) -> List[Dict[str, Any]]:
    """Offload one file to the English ASR service. Same segment schema and
    chunk/overlap semantics as chunk_and_transcribe_batched. Raises on any
    service failure so callers hit their normal error path (slot retry /
    file_status=error) instead of storing an empty transcript.

    `path` is read by the service from the local filesystem, so this only
    works while that service runs on this machine.

    No mid-file cancellation: the service call is atomic per file.
    """
    r = requests.post(
        f"{ENGLISH_ASR_URL}/transcribe",
        json={"path": os.path.abspath(path),
              "chunk_sec": chunk_sec, "overlap_sec": overlap_sec},
        timeout=int(os.environ.get("ENGLISH_ASR_TIMEOUT", "1800")))
    if r.status_code != 200:
        # The service puts WHY it failed in the response body. raise_for_status
        # discards the body, so a slot that died on an empty recording used to
        # record its error_msg as bare "500 Server Error" — true, unactionable,
        # and indistinguishable from the model being broken. Keep the tail of
        # the text: for a traceback that is the exception line, which is the
        # part worth showing on the queue page.
        try:
            detail = (r.json().get("error") or r.text)
        except ValueError:
            detail = r.text
        raise RuntimeError(f"english ASR service returned {r.status_code} for "
                           f"{path}: {detail.strip()[-500:]}")
    data = r.json()
    if "segments" not in data:
        raise RuntimeError(f"english ASR service error: {data.get('error', data)}")
    return data["segments"]


def transcribe_indic_remote(path: str, lang: str, mode: str = None) -> List[Dict[str, Any]]:
    """Offload one non-English file to the indic-transcribe service (:5007).

    Same segment schema as chunk_and_transcribe_batched, and the same failure
    policy as transcribe_english_remote: raise on anything other than 200 so a
    bad slot takes the normal retry path instead of storing an empty transcript.

    `lang` is the ISO code from languages.py and is REQUIRED — the service
    refuses to guess, because this checkpoint's own language ID is 0.26 top-1
    on Hindi and a wrong guess yields confidently wrong script rather than
    obvious noise.
    """
    payload = {"path": os.path.abspath(path), "lang": lang}
    if mode:
        payload["mode"] = mode
    r = requests.post(f"{INDIC_ASR_URL}/transcribe", json=payload,
                      timeout=int(os.environ.get("INDIC_ASR_TIMEOUT", "1800")))
    if r.status_code != 200:
        try:
            detail = (r.json().get("error") or r.text)
        except ValueError:
            detail = r.text
        raise RuntimeError(f"indic ASR service returned {r.status_code} for "
                           f"{path} ({lang}): {detail.strip()[-500:]}")
    data = r.json()
    if "segments" not in data:
        raise RuntimeError(f"indic ASR service error: {data.get('error', data)}")
    return data["segments"]

def _plan_chunks(duration_ms: int, chunk_ms: int, step_ms: int) -> List[tuple]:
    """The (start_ms, end_ms) windows to decode, in order.

    Kept as its own pass so the decode strategy can change without touching
    the boundaries: identical windows in, identical transcript out.
    """
    spans = []
    start_ms = 0
    while start_ms < duration_ms:
        end_ms = min(start_ms + chunk_ms, duration_ms)
        if end_ms - start_ms < 500:
            # A few-ms tail chunk crashes the acoustic model's conv padding
            # and carries no usable speech — skip it.
            break
        spans.append((start_ms, end_ms))
        start_ms += step_ms
    return spans


def _mem_feed_ok(path: str) -> bool:
    """Whether we can hand NeMo samples instead of a chunk file.

    NeMo's own loader is `sf.SoundFile(f).read(dtype='float32')`, and it skips
    resampling when the file is already at the model's 16 kHz and skips the
    downmix when it's mono. Under exactly those two conditions, reading the
    frames ourselves produces the identical array — so this is bit-identical,
    not merely equivalent. Anything else (other sample rate, stereo) must go
    through a file so NeMo still does its own resample/downmix.
    """
    try:
        info = sf.info(path)
        return info.samplerate == 16000 and info.channels == 1
    except Exception:
        return False


def _decode_many(model, payloads: list, language_id: str) -> List[str]:
    """Decode a batch through the model's current decoder. Each payload is
    either a chunk-file path or a float32 sample array — NeMo accepts both,
    and preserves input order in both routes (its loaders are built with
    shuffle=False and the collate function does not sort), so result k belongs
    to payload k.

    num_workers is pinned to 0 deliberately: left unset NeMo spawns up to
    min(batch_size, cpu_count-1) dataloader subprocesses *per call, per worker
    process*, which would quietly multiply into dozens of processes.
    """
    hypos = model.transcribe(payloads, language_id=language_id,
                             return_hypotheses=True, num_workers=0)
    if isinstance(hypos, tuple): hypos = hypos[0]
    return [(h.text if hasattr(h, "text") else str(h)).strip() for h in hypos]


def _decode_one(model, payload, language_id: str) -> str:
    """One chunk through the model's current decoder."""
    return _decode_many(model, [payload], language_id)[0]


def _batch_indices(spans: List[tuple], chunk_ms: int, batch_size: int) -> List[List[int]]:
    """Group chunk indices into decode batches, preserving order.

    A chunk shorter than the full window — in practice only the final one —
    is always decoded alone. NeMo's ConvSubsampling does not mask padded
    frames before its striding convolutions, so batching a short sample
    alongside full-length ones bleeds zero-padding into its tail and changes
    its transcript. Keeping every batch equal-length removes the only
    structural difference between batched and single decoding.
    """
    batches: List[List[int]] = []
    cur: List[int] = []
    for i, (s, e) in enumerate(spans):
        if e - s < chunk_ms:
            if cur:
                batches.append(cur)
                cur = []
            batches.append([i])
        else:
            cur.append(i)
            if len(cur) >= batch_size:
                batches.append(cur)
                cur = []
    if cur:
        batches.append(cur)
    return batches


def _ctc_repass(model, targets: List[tuple], language_id: str,
                raw_texts: List[Optional[str]], stats: Dict[str, Any]):
    """Re-decode the chunks RNNT returned empty for, using CTC, and splice the
    results back into raw_texts in place.

    Greedy RNNT can collapse into predicting blank for an entire chunk (seen on
    acoustically unusual audio, e.g. phone-in callers) with no way to
    self-correct mid-decode. CTC doesn't have this failure mode — each frame is
    classified independently.

    Done as one deferred pass rather than per chunk because
    change_decoding_strategy rebuilds the whole decoding object and its WER
    metric from config defaults; the old inline version paid that twice for
    every empty chunk. Skipped entirely when nothing came back empty, so a
    clean file never touches the decoder config at all.
    """
    if not targets:
        return
    model.change_decoding_strategy(OmegaConf.create({"strategy": "greedy"}),
                                   decoder_type="ctc")
    try:
        for idx, payload in targets:
            try:
                raw = _decode_one(model, payload, language_id)
            except Exception as e:
                print(f"Error in CTC re-pass for chunk {idx}: {e}")
                continue
            if raw:
                raw_texts[idx] = raw
                stats["ctc_recovered"] += 1
                print(f"[chunk {idx}] RNNT returned empty, recovered via CTC fallback")
    finally:
        model.change_decoding_strategy(
            OmegaConf.create({"strategy": "greedy_batch"}), decoder_type="rnnt")


def chunk_and_transcribe_batched(
    path: str,
    model: nemo_asr.models.EncDecCTCModel,
    language_id: str,
    job_id: str,
    cancelled_jobs: list, # Pass the shared cancel list here
    chunk_sec: int = ASR_CHUNK_SEC,
    overlap_sec: int = ASR_OVERLAP_SEC,
    out_dir: str = "chunks",
    stats: Optional[Dict[str, Any]] = None,
    batch_size: Optional[int] = None,
) -> List[Dict[str, Any]]:
    """Chunk `path`, decode every chunk, then merge the overlaps.

    Three passes — plan the windows, decode them, merge them — rather than one
    interleaved loop. The merge is what dedups the 7 s overlap between
    consecutive chunks and it is order-dependent, so isolating it means the
    decode strategy (batching, feed method) can change while the transcript
    assembly stays exactly as tuned.

    `stats`, when given, is filled in place with per-file timing so callers can
    report throughput without changing this function's return type: keys are
    n_chunks, decode_sec, io_sec (audio load + chunk export/remove),
    ctc_fallbacks (chunks RNNT returned empty for) and ctc_recovered (of those,
    how many CTC rescued). Updated as work proceeds so an early cancel still
    leaves usable numbers.
    """
    if stats is None:
        stats = {}
    stats.update({"n_chunks": 0, "decode_sec": 0.0, "io_sec": 0.0,
                  "ctc_fallbacks": 0, "ctc_recovered": 0})

    use_mem = ASR_FEED == "mem" and _mem_feed_ok(path)
    batch_size = max(1, batch_size if batch_size is not None else ASR_BATCH)
    stats["feed"] = "mem" if use_mem else "file"
    stats["batch"] = batch_size

    _t0 = time.perf_counter()
    if use_mem:
        # Streaming reads: never materialise the whole file. A 1-hour slot is
        # ~115 MB, and pydub would hold that plus a copy per slice.
        handle = sf.SoundFile(path)
        sr = handle.samplerate
        # Match pydub's len(): milliseconds rounded from the frame count, so
        # the planned windows and the tail-skip are unchanged.
        duration_ms = round(handle.frames / sr * 1000)
        audio = None
    else:
        handle = None
        audio = AudioSegment.from_file(path)
        duration_ms = len(audio)
    stats["io_sec"] += time.perf_counter() - _t0

    chunk_ms = chunk_sec * 1000
    step_ms = max(chunk_ms - overlap_sec * 1000, 1)
    spans = _plan_chunks(duration_ms, chunk_ms, step_ms)

    temp_chunk_dir = None
    if not use_mem:
        base_name = os.path.splitext(os.path.basename(path))[0]
        temp_chunk_dir = os.path.join(out_dir, base_name)
        os.makedirs(temp_chunk_dir, exist_ok=True)

    # --- decode pass: raw_texts[i] is None when chunk i could not be decoded
    # (it then contributes no segment at all, as before) --------------------
    raw_texts: List[Optional[str]] = [None] * len(spans)
    empties: List[tuple] = []           # (index, payload) awaiting CTC
    keep_paths: Dict[int, str] = {}     # chunk files the CTC re-pass still needs
    decoded = 0

    def _materialise(i):
        """Produce the payload for chunk i, plus the temp path if one was
        written (None in mem mode)."""
        start_ms, end_ms = spans[i]
        if use_mem:
            start_frame = start_ms * sr // 1000
            end_frame = min(end_ms * sr // 1000, handle.frames)
            handle.seek(start_frame)
            return handle.read(end_frame - start_frame, dtype="float32"), None
        chunk_path = os.path.join(temp_chunk_dir, f"chunk_{i:04d}.wav")
        audio[start_ms:end_ms].export(chunk_path, format="wav")
        return chunk_path, chunk_path

    try:
        for batch in _batch_indices(spans, chunk_ms, batch_size):
            # --- CRITICAL: Check if job was cancelled during transcription ---
            if job_id in cancelled_jobs:
                print(f"🛑 Job {job_id} cancelled. Stopping transcription mid-file.")
                break

            _t0 = time.perf_counter()
            payloads, paths = [], {}
            for i in batch:
                payload, chunk_path = _materialise(i)
                payloads.append(payload)
                if chunk_path:
                    paths[i] = chunk_path
            stats["io_sec"] += time.perf_counter() - _t0

            _decode_t0 = time.perf_counter()
            try:
                texts = _decode_many(model, payloads, language_id)
            except Exception as e:
                # One bad chunk must not cost the whole batch: fall back to
                # decoding this batch one chunk at a time so the loss stays at
                # a single chunk, exactly as it was before batching.
                print(f"Batch decode failed for chunks {batch}: {e}; retrying individually")
                texts = []
                for i, payload in zip(batch, payloads):
                    try:
                        texts.append(_decode_one(model, payload, language_id))
                    except Exception as e2:
                        print(f"Error in chunk {i}: {e2}")
                        texts.append(None)
            finally:
                stats["decode_sec"] += time.perf_counter() - _decode_t0

            for i, payload, text in zip(batch, payloads, texts):
                raw_texts[i] = text
                if text == "":
                    stats["ctc_fallbacks"] += 1
                    empties.append((i, payload))
                    if i in paths:
                        keep_paths[i] = paths.pop(i)

            _t0 = time.perf_counter()
            for chunk_path in paths.values():
                if os.path.exists(chunk_path):
                    os.remove(chunk_path)
            stats["io_sec"] += time.perf_counter() - _t0

            decoded = batch[-1] + 1
            stats["n_chunks"] = decoded

        _decode_t0 = time.perf_counter()
        _ctc_repass(model, empties, language_id, raw_texts, stats)
        stats["decode_sec"] += time.perf_counter() - _decode_t0
    finally:
        if handle is not None:
            handle.close()
        _t0 = time.perf_counter()
        for p in keep_paths.values():
            if os.path.exists(p):
                try:
                    os.remove(p)
                except OSError:
                    pass
        stats["io_sec"] += time.perf_counter() - _t0

    # --- merge pass: unchanged accumulation over the decoded chunks, in order
    segments: List[Dict[str, Any]] = []
    accumulated_text = ""
    for i in range(decoded):
        raw = raw_texts[i]
        if raw is None:      # decode failed for this chunk — contributes nothing
            continue
        start_ms, end_ms = spans[i]
        accumulated_text, text_out = _merge_chunk_text(accumulated_text, raw)
        segments.append({
            "start": start_ms / 1000.0,
            "end": end_ms / 1000.0,
            "text": text_out
        })

    return segments

def delete_folder(path: str):
    if os.path.exists(path):
        try:
            shutil.rmtree(path)
        except:
            pass