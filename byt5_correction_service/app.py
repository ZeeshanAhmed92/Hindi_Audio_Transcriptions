"""Hindi ASR-correction microservice (ByT5, byte-level seq2seq).

The dashboard venv is pinned to the AI4Bharat NeMo fork (1.23), whose
transformers pin is far older than the 4.47 this ByT5 checkpoint was saved
with. So the corrector runs in its own venv and the ingest pipeline offloads
Hindi segments here over HTTP (same isolation rationale as the Parakeet
English ASR service).

Model: a fine-tuned google/byt5-small (T5ForConditionalGeneration), local at
../Models/byt5-asr-correction. Byte-level, so it operates on raw UTF-8 and
happily rewrites Devanagari. It is HINDI-ONLY here: on other Indic scripts it
tends to rewrite toward Devanagari, so the client only ever sends language ==
"hindi". Correction is additive downstream — the matcher also matches the
original text — so a bad rewrite can never drop an existing alert.

  GET  /health   -> {"ok": true, "model": ..., "device": ...}
  POST /correct  -> {"texts": ["...", ...]}
                 -> {"corrected": ["...", ...]}   (aligned 1:1 with input;
                    empty items and any per-batch failure pass through
                    unchanged)
"""
import os
import threading
import time
import traceback

import torch
from flask import Flask, request, jsonify
from transformers import AutoTokenizer, T5ForConditionalGeneration

_HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.environ.get(
    "BYT5_MODEL_PATH", os.path.join(_HERE, "..", "Models", "byt5-asr-correction"))
PORT = int(os.environ.get("BYT5_CORRECTION_PORT", "5007"))
# Default CPU: byt5-small is small but VRAM on this box is contended by the
# IndicConformer pool + Parakeet, and correction is async / off the live-air
# path. Set BYT5_DEVICE=cuda if the added slot lag matters.
DEVICE = os.environ.get("BYT5_DEVICE",
                        "cuda" if os.environ.get("BYT5_FORCE_CUDA") else "cpu")
BATCH_SIZE = int(os.environ.get("BYT5_BATCH", "8"))
# Byte-level: one Devanagari char is ~3 bytes/tokens, so a 30 s segment can be
# ~1k tokens. Truncate inputs here and bound generation to roughly the input
# length (correction is near length-preserving).
MAX_INPUT = int(os.environ.get("BYT5_MAX_INPUT", "1024"))
GEN_MARGIN = int(os.environ.get("BYT5_GEN_MARGIN", "32"))
NUM_BEAMS = int(os.environ.get("BYT5_NUM_BEAMS", "1"))

app = Flask(__name__)
_model = None
_tokenizer = None
# One generation at a time: the GPU (when used) is shared with the ASR pools.
_infer_lock = threading.Lock()


def _load_model():
    global _model, _tokenizer
    t0 = time.time()
    print(f"Loading ByT5 corrector from {MODEL_PATH} on {DEVICE} ...",
          flush=True)
    _tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
    m = T5ForConditionalGeneration.from_pretrained(MODEL_PATH)
    m = m.to(DEVICE)
    m.eval()
    _model = m
    print(f"Model ready in {time.time() - t0:.0f}s", flush=True)


def _correct_batch(texts):
    """Correct a sub-batch; returns a list aligned 1:1 with texts."""
    enc = _tokenizer(texts, return_tensors="pt", padding=True,
                     truncation=True, max_length=MAX_INPUT)
    input_ids = enc.input_ids.to(DEVICE)
    attn = enc.attention_mask.to(DEVICE)
    max_new = min(MAX_INPUT, int(input_ids.shape[1]) + GEN_MARGIN)
    with torch.inference_mode():
        out = _model.generate(input_ids, attention_mask=attn,
                              max_new_tokens=max_new, num_beams=NUM_BEAMS)
    return [_tokenizer.decode(o, skip_special_tokens=True).strip() for o in out]


def _correct_texts(texts):
    """Correct a list of texts. Empty items pass through; a failed sub-batch
    falls back to the originals for that sub-batch so a bad input never drops
    the whole slot."""
    out = list(texts)
    # index the non-empty items, correct them in sub-batches
    idxs = [i for i, t in enumerate(texts) if t and t.strip()]
    for b in range(0, len(idxs), BATCH_SIZE):
        chunk = idxs[b:b + BATCH_SIZE]
        batch_texts = [texts[i] for i in chunk]
        try:
            corrected = _correct_batch(batch_texts)
        except Exception:
            traceback.print_exc()
            continue  # leave originals in place for this sub-batch
        for i, c in zip(chunk, corrected):
            if c:  # never replace with an empty string
                out[i] = c
    return out


@app.route("/health")
def health():
    return jsonify({"ok": _model is not None, "model": MODEL_PATH,
                    "device": DEVICE})


@app.route("/correct", methods=["POST"])
def correct():
    data = request.get_json(force=True)
    texts = data.get("texts")
    if texts is None:
        return jsonify({"error": "missing 'texts'"}), 400
    if not isinstance(texts, list):
        return jsonify({"error": "'texts' must be a list"}), 400
    t0 = time.time()
    try:
        with _infer_lock:
            corrected = _correct_texts([str(t or "") for t in texts])
    except Exception:
        return jsonify({"error": traceback.format_exc()}), 500
    finally:
        if DEVICE == "cuda":
            torch.cuda.empty_cache()
    return jsonify({"corrected": corrected,
                    "elapsed_sec": round(time.time() - t0, 1)})


if __name__ == "__main__":
    _load_model()
    app.run(host="0.0.0.0", port=PORT, threaded=True)
