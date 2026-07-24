"""English ASR microservice (NVIDIA Parakeet, NeMo 2.x).

The main pipeline's venv is pinned to the AI4Bharat NeMo fork (1.23) for the
IndicConformer models, which cannot load Parakeet TDT v2/v3 checkpoints
(NeMo >= 2.2 config schema). This service runs them in its own venv and the
main service offloads language == "english" here over HTTP.

Chunking mirrors utils.chunk_and_transcribe_batched (30 s / 5 s overlap with
word-overlap dedup merge) so segment timing stays compatible with the
dashboard's alert offsets and player seek.

  GET  /health      -> {"ok": true, "model": ..., "device": ...}
  POST /transcribe  -> {"path": "/abs/file.wav", "chunk_sec": 30, "overlap_sec": 5}
                    -> {"segments": [{"start": s, "end": e, "text": ...}], ...}
"""
import os
import threading
import time
import traceback

import torch
from flask import Flask, request, jsonify
from pydub import AudioSegment
import nemo.collections.asr as nemo_asr

MODEL_NAME = os.environ.get("PARAKEET_MODEL", "nvidia/parakeet-tdt-0.6b-v2")
PORT = int(os.environ.get("ENGLISH_ASR_PORT", "5006"))
DEVICE = os.environ.get("ENGLISH_ASR_DEVICE",
                        "cuda" if torch.cuda.is_available() else "cpu")
BATCH_SIZE = int(os.environ.get("ENGLISH_ASR_BATCH", "4"))
TMP_DIR = os.environ.get("ENGLISH_ASR_TMP", "./chunks")

app = Flask(__name__)
_model = None
# One transcription at a time: the GPU is shared with the IndicConformer
# worker pool, and concurrent batched inference would spike VRAM.
_infer_lock = threading.Lock()


def _load_model():
    global _model
    t0 = time.time()
    print(f"Loading {MODEL_NAME} on {DEVICE} ...", flush=True)
    m = nemo_asr.models.ASRModel.from_pretrained(model_name=MODEL_NAME)
    m = m.to(DEVICE)
    m.eval()
    _model = m
    print(f"Model ready in {time.time() - t0:.0f}s", flush=True)


# --- overlap-merge, identical semantics to utils.py ---

def _longest_suffix_prefix_word_overlap(prev_text, curr_text):
    prev_w = prev_text.split()
    curr_w = curr_text.split()
    max_n = min(len(prev_w), len(curr_w))
    for n in range(max_n, 0, -1):
        if prev_w[-n:] == curr_w[:n]:
            return n
    return 0


def _merge_chunk_text(accumulated, curr_raw):
    curr = curr_raw.strip()
    if not accumulated:
        return curr, curr
    if not curr:
        return accumulated, ""
    n = _longest_suffix_prefix_word_overlap(accumulated, curr)
    incremental = " ".join(curr.split()[n:]).strip()
    if not incremental:
        return accumulated, ""
    sep = "" if accumulated[-1:] in " \n\t" else " "
    return accumulated + sep + incremental, incremental


def _transcribe_file(path, chunk_sec=30, overlap_sec=5):
    audio = AudioSegment.from_file(path)
    duration_ms = len(audio)
    chunk_ms = chunk_sec * 1000
    step_ms = max(chunk_ms - overlap_sec * 1000, 1)

    base = os.path.splitext(os.path.basename(path))[0]
    tmp = os.path.join(TMP_DIR, f"{base}_{os.getpid()}_{threading.get_ident()}")
    os.makedirs(tmp, exist_ok=True)

    spans, paths = [], []
    start_ms, i = 0, 0
    while start_ms < duration_ms:
        end_ms = min(start_ms + chunk_ms, duration_ms)
        if end_ms - start_ms < 500:
            break  # sub-0.5 s tail: no speech, can crash conv padding
        p = os.path.join(tmp, f"chunk_{i:04d}.wav")
        audio[start_ms:end_ms].export(p, format="wav")
        spans.append((start_ms / 1000.0, end_ms / 1000.0))
        paths.append(p)
        start_ms += step_ms
        i += 1

    try:
        with torch.inference_mode():
            hypos = _model.transcribe(paths, batch_size=BATCH_SIZE)
        if isinstance(hypos, tuple):
            hypos = hypos[0]
        segments, accumulated = [], ""
        for (s, e), h in zip(spans, hypos):
            raw = (h.text if hasattr(h, "text") else str(h)).strip()
            accumulated, text_out = _merge_chunk_text(accumulated, raw)
            segments.append({"start": s, "end": e, "text": text_out})
        return segments
    finally:
        for p in paths:
            try:
                os.remove(p)
            except OSError:
                pass
        try:
            os.rmdir(tmp)
        except OSError:
            pass


@app.route("/health")
def health():
    return jsonify({"ok": _model is not None, "model": MODEL_NAME,
                    "device": DEVICE})


@app.route("/transcribe", methods=["POST"])
def transcribe():
    data = request.get_json(force=True)
    path = data.get("path")
    if not path or not os.path.isfile(path):
        return jsonify({"error": f"file not found: {path}"}), 404
    chunk_sec = int(data.get("chunk_sec", 30))
    overlap_sec = int(data.get("overlap_sec", 5))
    t0 = time.time()
    try:
        with _infer_lock:
            segments = _transcribe_file(path, chunk_sec, overlap_sec)
    except Exception:
        return jsonify({"error": traceback.format_exc()}), 500
    finally:
        if DEVICE == "cuda":
            torch.cuda.empty_cache()
    return jsonify({"segments": segments, "model": MODEL_NAME,
                    "elapsed_sec": round(time.time() - t0, 1)})


if __name__ == "__main__":
    os.makedirs(TMP_DIR, exist_ok=True)
    _load_model()
    app.run(host="0.0.0.0", port=PORT, threaded=True)
