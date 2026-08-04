#!/usr/bin/env bash
# One-time setup for the ByT5 Hindi ASR-correction service venv.
# Own venv: this ByT5 checkpoint was saved with transformers 4.47, far newer
# than the transformers the AI4Bharat NeMo-1.23 dashboard venv is pinned to.
set -euo pipefail
cd "$(dirname "$0")"

# 3.10.12 is what is actually installed here; 3.10.14 (the original default)
# is not, so setup died on a missing interpreter. Override with PY= if needed.
PY="${PY:-$HOME/.pyenv/versions/3.10.12/bin/python}"

"$PY" -m venv .venv
.venv/bin/pip install -U pip setuptools wheel
# CPU torch by default (service defaults to BYT5_DEVICE=cpu); swap the index
# URL for a CUDA wheel if you set BYT5_DEVICE=cuda.
.venv/bin/pip install torch --index-url https://download.pytorch.org/whl/cpu
.venv/bin/pip install "transformers>=4.47" flask
echo "Done. Model is local at ../Models/byt5-asr-correction (no download)."
echo "Run with: .venv/bin/python app.py   (or ./run.sh to start detached)"
