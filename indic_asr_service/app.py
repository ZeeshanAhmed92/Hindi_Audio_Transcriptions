"""Indic ASR service — bodhan-ai/indic-transcribe-core for every non-English language.

Why a SERVICE and not a model inside the worker pool, exactly as English already
is: this checkpoint's code needs transformers >= 4.54 (the Cache refactor), and
the pool's venv is pinned at 4.46 because NeMo 1.23 and the IndicConformer
checkpoints need it there. Upgrading in place would put the live pipeline at
risk for no gain, so the model lives here in its own venv and the pool talks
HTTP — the same reasoning that put Parakeet behind :5006.

One multilingual checkpoint replaces 22 per-language .nemo files, so there is no
model swap on a language change: `lang` is a prompt token, not a reload. That
removes the reload stall the pool pays today whenever consecutive slots differ.

Audio is cut at natural pauses into pieces of at most 30 s (the length the model
trains on; past it a single pass degenerates into repetition) and the pieces are
decoded in batches. Batching is the whole performance story: a 30 s piece is only
~375 encoder frames, so one-at-a-time leaves the GPU idle. Measured on an
RTX 3060 against this repo's own audio: batch 1 -> RTF 0.090, batch 8 -> 0.017,
batch 16 -> 0.0098, i.e. a broadcast hour in ~35 s. Output is byte-identical
between batch 4 and batch 16.
"""
import os
import threading
import time
import traceback

# The CUDA allocator reads this once, at the first allocation, so it is set
# before torch. Its own variable rather than PYTORCH_CUDA_ALLOC_CONF in .env,
# which run_all.sh would hand to every service. expandable_segments cut the
# batch 32 x 2-at-once peak 9744 -> 8964 MiB, output byte-identical
# (2026-10-11): concurrent decodes otherwise strand reserved-but-unused blocks
# — the one OOM in testing had 3.4 GiB of those.
if os.environ.get("INDIC_ASR_ALLOC_CONF"):
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = os.environ["INDIC_ASR_ALLOC_CONF"]

import torch
from flask import Flask, request, jsonify

PORT        = int(os.environ.get("INDIC_ASR_PORT", "5007"))
MODEL_REPO  = os.environ.get("INDIC_ASR_REPO", "bodhan-ai/indic-transcribe-core")
MODEL_DIR   = os.environ.get("INDIC_ASR_DIR", "")
BATCH       = int(os.environ.get("INDIC_ASR_BATCH", "16"))
MODE        = os.environ.get("INDIC_ASR_MODE", "native")
# Files decoded at once, all sharing ONE copy of the weights. 1 was right while
# this shared a 12 GB card with English/translate/translit: an Indic peak left
# ~150-300 MiB free, no room for a second decode. On a card of its own the
# autoregressive decoder leaves ~half the SMs idle at 1 (see the header).
CONCURRENCY = max(1, int(os.environ.get("INDIC_ASR_CONCURRENCY", "1")))
DEVICE      = "cuda" if torch.cuda.is_available() else "cpu"

app = Flask(__name__)
_model = None
_infer_lock = threading.BoundedSemaphore(CONCURRENCY)   # decodes in flight


class NoAudio(Exception):
    """The file holds no decodable audio — a source problem, not a model fault."""


def _resolve_dir():
    global MODEL_DIR
    if MODEL_DIR and os.path.isdir(MODEL_DIR):
        return MODEL_DIR
    from huggingface_hub import snapshot_download
    # The repo ships the SAME weights twice: model.safetensors for this path and
    # nemo/*.nemo for a NeMo 2.x install. Pulling both would waste 4.9 GB.
    MODEL_DIR = snapshot_download(
        MODEL_REPO,
        allow_patterns=["*.py", "*.json", "*.model", "*.safetensors"],
        ignore_patterns=["nemo/*", "banner.png"])
    return MODEL_DIR


def _load_model():
    global _model
    import sys
    d = _resolve_dir()
    sys.path.insert(0, d)
    from indic_transcribe import IndicTranscribe
    from modeling_indic_canary import IndicCanaryForConditionalGeneration
    from feature_extraction_indic_canary import IndicCanaryFeatureExtractor
    from tokenization_indic_canary import IndicCanaryTokenizer
    dt = torch.bfloat16 if DEVICE == "cuda" else torch.float32
    # IndicTranscribe.from_pretrained passes dtype=, which transformers only
    # accepts from 4.56. Building the three pieces here works on 4.54+ and
    # leaves the downloaded repo untouched.
    mdl = IndicCanaryForConditionalGeneration.from_pretrained(d, torch_dtype=dt)
    _model = IndicTranscribe(
        mdl.to(DEVICE).eval(),
        IndicCanaryFeatureExtractor.from_pretrained(d, device=DEVICE),
        IndicCanaryTokenizer.from_pretrained(d), DEVICE)
    gpu = (f" [{torch.cuda.get_device_name(0)}, CUDA_VISIBLE_DEVICES="
           f"{os.environ.get('CUDA_VISIBLE_DEVICES', 'all')}]" if DEVICE == "cuda" else "")
    print(f"[indic-asr] {MODEL_REPO} loaded on {DEVICE}{gpu} "
          f"(batch {BATCH}, concurrency {CONCURRENCY})", flush=True)
    return _model


def _load_audio(path):
    import soundfile as sf
    import torchaudio
    data, sr = sf.read(path, dtype="float32", always_2d=True)
    wav = torch.as_tensor(data).mean(dim=1)
    if sr != 16000:
        wav = torchaudio.functional.resample(wav, sr, 16000)
    if wav.numel() < 1600:
        raise NoAudio(f"{path}: under 0.1 s of audio")
    return wav


def _decode_batch(pieces, lang, mode):
    """Decode a list of waveforms in ONE forward pass.

    Pieces are right-padded to the longest in the batch, but the TRUE lengths go
    to the feature extractor and the encoder mask is built from the returned
    feature lengths — so padding cannot bleed into a short piece's transcript.
    """
    from indic_transcribe import MODES
    itn, romanized = MODES[mode]
    m = _model
    lens = torch.tensor([p.shape[0] for p in pieces])
    width = max(int(lens.max()), m.fe.sample_rate)          # the wrapper's 1 s floor
    batch = torch.zeros(len(pieces), width)
    for i, p in enumerate(pieces):
        batch[i, : p.shape[0]] = p
    feats, feat_lens = m.fe(batch.to(DEVICE), lens.to(DEVICE))
    mask = (torch.arange(feats.size(2), device=DEVICE)[None, :]
            < feat_lens[:, None]).long()
    prompt = m.tokenizer.encode_prompt(lang, itn=itn, romanized=romanized)
    ids = torch.tensor([prompt], device=DEVICE).repeat(len(pieces), 1)
    with torch.inference_mode():
        out = m.model.generate(input_features=feats, attention_mask=mask,
                               decoder_input_ids=ids, max_new_tokens=512)
    return [m.tokenizer.decode(m.tokenizer.strip_prompt_and_trim(r.tolist(), prompt))
            for r in out]


def _transcribe_file(path, lang, mode=None):
    """-> [{start, end, text}] — the schema chunk_and_transcribe_batched returns.

    No overlap and so no overlap merge: pieces are cut at silence, which is
    where the fixed-window pipeline needed 5 s of overlap and difflib alignment
    to repair words split across a boundary.
    """
    from long_form import (split_on_silence, _repetition, _collapse_repeats,
                           LOOP_REPETITION, LOOP_MIN_WORDS)
    mode = mode or MODE
    wav = _load_audio(path)
    spans = [(a, b) for a, b in split_on_silence(wav) if b - a >= 1600]
    if not spans:
        raise NoAudio(f"{path}: no speech after silence splitting")

    segments = []
    for i in range(0, len(spans), BATCH):
        grp = spans[i:i + BATCH]
        pieces = [wav[a:b] for a, b in grp]
        texts = _decode_batch(pieces, lang, mode)
        for (a, b), txt, piece in zip(grp, texts, pieces):
            words = (txt or "").split()
            # A piece whose output is one phrase on repeat has degenerated; split
            # it and decode the halves, which changes what the decoder conditions
            # on and breaks the loop. Rare, so it stays off the batched path.
            if len(words) >= LOOP_MIN_WORDS and _repetition(words) > LOOP_REPETITION:
                half = piece.numel() / 16000 / 2
                parts = split_on_silence(piece, target=half, hard_max=half + 2.0)
                if len(parts) < 2:
                    mid = piece.numel() // 2
                    parts = [(0, mid), (mid, piece.numel())]
                sub = [piece[x:y] for x, y in parts if y - x >= 1600]
                retry = _decode_batch(sub, lang, mode) if sub else []
                txt = " ".join(t.strip() for t in retry if t and t.strip())
                w2 = txt.split()
                if len(w2) >= LOOP_MIN_WORDS and _repetition(w2) > LOOP_REPETITION:
                    txt = " ".join(_collapse_repeats(w2))
            txt = (txt or "").strip()
            if txt:
                segments.append({"start": a / 16000.0, "end": b / 16000.0,
                                 "text": txt})
    return segments


@app.route("/health")
def health():
    return jsonify({"ok": _model is not None, "model": MODEL_REPO,
                    "device": DEVICE, "batch": BATCH, "mode": MODE,
                    "concurrency": CONCURRENCY})


@app.route("/transcribe", methods=["POST"])
def transcribe():
    data = request.get_json(force=True)
    path = data.get("path")
    lang = data.get("lang")
    if not path or not os.path.isfile(path):
        return jsonify({"error": f"file not found: {path}"}), 404
    if not lang:
        # Never identified here. The caller knows the channel's language from
        # channel_config; this model's own LID is 0.26 top-1 on Hindi and a
        # wrong guess yields confidently wrong SCRIPT rather than visible noise.
        return jsonify({"error": "lang is required (no auto-detect)"}), 400
    t0 = time.time()
    try:
        with _infer_lock:
            segments = _transcribe_file(path, lang, data.get("mode"))
    except NoAudio as e:
        return jsonify({"error": str(e)}), 422
    except Exception:
        return jsonify({"error": traceback.format_exc()}), 500
    finally:
        if DEVICE == "cuda":
            torch.cuda.empty_cache()
    return jsonify({"segments": segments, "model": MODEL_REPO,
                    "elapsed_sec": round(time.time() - t0, 1)})


if __name__ == "__main__":
    _load_model()
    app.run(host="0.0.0.0", port=PORT, threaded=True)
