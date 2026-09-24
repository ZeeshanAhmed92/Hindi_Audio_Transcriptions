#!/usr/bin/env bash
# Create this service's venv. Run once; slow only because of the model download.
#
# The venv inherits the pool env's site-packages (torch, torchaudio, soundfile,
# sentencepiece — several GB already on disk) and installs ONLY a newer
# transformers over the top. The model code needs >= 4.54 for the Cache
# refactor; the pool env is pinned at 4.46 for NeMo 1.23 and must stay there.
set -euo pipefail
cd "$(dirname "$0")"
BASE_PY="${BASE_PY:-$HOME/.pyenv/versions/3.10.12/envs/hindi_transcription/bin/python}"
[ -x "$BASE_PY" ] || { echo "base python not found: $BASE_PY"; exit 1; }

"$BASE_PY" -m venv --system-site-packages .venv
# --system-site-packages resolves to the UNDERLYING 3.10.12, not the pyenv
# virtualenv, so torch would be missing. Point at the pool env explicitly.
SP="$("$BASE_PY" -c 'import site;print(site.getsitepackages()[0])')"
echo "$SP" > .venv/lib/python3.10/site-packages/_base_env.pth

.venv/bin/pip install -q --upgrade pip
.venv/bin/pip install -q "transformers>=4.54,<5" flask huggingface_hub
.venv/bin/python - <<'PY'
import torch, transformers, flask
print("torch", torch.__version__, "cuda", torch.cuda.is_available())
print("transformers", transformers.__version__)
from transformers import DynamicCache
assert hasattr(DynamicCache(), "layers"), "transformers too old for this checkpoint"
print("setup OK")
PY
