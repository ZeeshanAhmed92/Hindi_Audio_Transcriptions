#!/usr/bin/env bash
# One-time setup for the translation service venv.
#
# The version pin is the whole reason this is a separate venv: IndicTrans2
# ships its own modeling code (trust_remote_code) written against the
# transformers 4.4x cache API, and indexes past_key_values as a tuple. On
# 4.5x+ that is an EncoderDecoderCache and generate() dies with
# "'NoneType' object has no attribute 'shape'" — after loading the weights
# successfully, so the failure looks like a model problem rather than a
# library one.
set -euo pipefail
cd "$(dirname "$0")"

PY="${PY:-$HOME/.pyenv/versions/3.12.3/bin/python}"

"$PY" -m venv .venv
.venv/bin/pip install -U pip wheel
.venv/bin/pip install -r requirements.txt
echo "Done. Run with: .venv/bin/python app.py"
echo "First start downloads ai4bharat/indictrans2-en-indic-1B (~4.2 GB)."
