#!/usr/bin/env bash
# One-time setup for the transliteration service venv.
# Requires a Python 3.10 interpreter (fairseq does not build on newer).
set -euo pipefail
cd "$(dirname "$0")"

PY="${PY:-$HOME/.pyenv/versions/3.10.14/bin/python}"

"$PY" -m venv .venv
# pip must stay <24.1: fairseq's omegaconf<2.1 dependency ships invalid
# metadata ("PyYAML>=5.1.*") that newer pip hard-rejects.
.venv/bin/pip install "pip==23.3.2" "setuptools<70" wheel "cython<3"
.venv/bin/pip install torch==2.1.2 --index-url https://download.pytorch.org/whl/cpu
.venv/bin/pip install numpy==1.23.5
# The PyPI sdist of fairseq 0.12.2 is broken (missing clib .cpp files) —
# install from the git tag instead.
.venv/bin/pip install --no-build-isolation "fairseq @ git+https://github.com/facebookresearch/fairseq.git@v0.12.2"
.venv/bin/pip install ai4bharat-transliteration==1.1.3 flask
echo "Done. Run with: .venv/bin/python app.py   (first start downloads the IndicXlit model)"
