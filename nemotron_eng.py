# %%
import os
import subprocess
import torch
import numpy as np
import soundfile as sf
import librosa

import nemo.collections.asr as nemo_asr
from omegaconf import open_dict

# %%
# ==============================
# CONFIG
# ==============================
VIDEO_PATH = "ETNOW_20260120_1000.mp4"
MODEL_PATH = "./Models/nemotron-speech-streaming-en-0.6b.nemo"

TARGET_SR = 16000
CHUNK_SEC = 60

# %%
# ==============================
# CLEAN BASE NAME (REMOVE .mpd)
# ==============================
filename = os.path.basename(VIDEO_PATH)

# Remove last extension (.mp4)
name_no_ext = os.path.splitext(filename)[0]

# Remove .mpd if present
clean_base_name = name_no_ext.replace(".mpd", "")

AUDIO_PATH = f"{clean_base_name}.wav"
TRANSCRIPT_PATH = f"{clean_base_name}.txt"

# %%
# ==============================
# LOAD ASR MODEL
# ==============================
print("🚀 Loading ASR model...")

asr_model = nemo_asr.models.ASRModel.restore_from(
    restore_path=MODEL_PATH
)

device = "cuda" if torch.cuda.is_available() else "cpu"
asr_model.to(device)

# %%
# ==============================
# ENABLE TIMESTAMPS
# ==============================
decoding_cfg = asr_model.cfg.decoding
with open_dict(decoding_cfg):
    decoding_cfg.strategy = "greedy"
    decoding_cfg.compute_timestamps = True
    decoding_cfg.preserve_alignments = True

asr_model.change_decoding_strategy(decoding_cfg, verbose=False)

# %%
# ==============================
# VIDEO → AUDIO
# ==============================
def video_to_audio(video_path: str, wav_path: str):
    print(f"🎧 Extracting audio → {wav_path}")
    command = [
        "ffmpeg", "-y",
        "-i", video_path,
        "-vn",
        "-ac", "1",
        "-ar", str(TARGET_SR),
        "-sample_fmt", "s16",
        wav_path
    ]

    subprocess.run(
        command,
        check=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE
    )

video_to_audio(VIDEO_PATH, AUDIO_PATH)

# %%
# ==============================
# LOAD & PREPROCESS AUDIO
# ==============================
print("🔊 Loading audio...")

audio, sr = sf.read(AUDIO_PATH, dtype="float32")

if audio.ndim > 1:
    audio = np.mean(audio, axis=1)

if sr != TARGET_SR:
    audio = librosa.resample(audio, orig_sr=sr, target_sr=TARGET_SR)

# Normalize
max_val = np.max(np.abs(audio))
if max_val > 0:
    audio /= max_val

# %%
# ==============================
# SPLIT INTO CHUNKS
# ==============================
chunk_samples = TARGET_SR * CHUNK_SEC

chunks = [
    audio[i : i + chunk_samples]
    for i in range(0, len(audio), chunk_samples)
]

print(f"🧩 Total chunks: {len(chunks)}")


# %%
# ==============================
# TRANSCRIBE
# ==============================
transcriptions = []

with torch.no_grad():
    for idx, chunk in enumerate(chunks):
        print(f"📝 Transcribing chunk {idx + 1}/{len(chunks)}")

        result = asr_model.transcribe(
            [chunk],
            batch_size=1,
            return_hypotheses=True,
            timestamps=True
        )

        hyp = result[0]
        text = hyp.text.strip() if hyp.text else ""
        transcriptions.append(text)

# %%
# ==============================
# SAVE TRANSCRIPTION
# ==============================
print(f"💾 Saving transcription → {TRANSCRIPT_PATH}")

with open(TRANSCRIPT_PATH, "w", encoding="utf-8") as f:
    for i, text in enumerate(transcriptions):
        start = i * CHUNK_SEC
        end = start + CHUNK_SEC
        f.write(f"{start:6.2f} – {end:6.2f} secs\n")
        f.write(text + "\n\n")

print("\n✅ DONE")
print(f"🎧 Audio saved as        → {AUDIO_PATH}")
print(f"📄 Transcription saved  → {TRANSCRIPT_PATH}")