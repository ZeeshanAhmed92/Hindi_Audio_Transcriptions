#!/usr/bin/env bash
# One-time setup for the English ASR (Parakeet) service venv.
# Own venv: Parakeet TDT v2/v3 need NeMo >= 2.2, while the main pipeline is
# pinned to the AI4Bharat NeMo fork (1.23) for the IndicConformer models.
set -euo pipefail
cd "$(dirname "$0")"

PY="${PY:-$HOME/.pyenv/versions/3.10.14/bin/python}"

"$PY" -m venv .venv
.venv/bin/pip install -U pip setuptools wheel
# nemo_toolkit[asr] resolves its own torch (CUDA 12 wheels from PyPI).
# --no-cache-dir: the torch + nvidia wheels are ~5 GB; don't double them
# in the pip cache on this 90%-full disk.
.venv/bin/pip install -U "nemo_toolkit[asr]" cuda-python
.venv/bin/pip install  flask pydub
echo "Done. Run with: .venv/bin/python app.py   (first start downloads the Parakeet model, ~2.4 GB)"
