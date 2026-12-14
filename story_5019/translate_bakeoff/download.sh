#!/bin/bash
# Translation bake-off downloads (user 2026-11-14 "ok go ahead"). Logs: logs/download.log
B=/home/mediaplanet/.cache/translate_bakeoff; PY=/home/mediaplanet/.pyenv/versions/intelli_search/bin/python
log(){ echo "$(date '+%F %T') $*" >> $B/logs/download.log; }
log start
$PY - <<'P' >> $B/logs/download.log 2>&1
from huggingface_hub import snapshot_download, hf_hub_download
B = "/home/mediaplanet/.cache/translate_bakeoff"
p = snapshot_download("ai4bharat/indictrans2-indic-en-1B", allow_patterns=["*.json", "*.py", "model.SRC", "model.TGT", "model.safetensors"]); print("IT2", p, flush=True)
p = hf_hub_download("mradermacher/sarvam-translate-GGUF", "sarvam-translate.Q8_0.gguf", local_dir=f"{B}/models"); print("SARVAM", p, flush=True)
p = snapshot_download("bodhan-ai/indic-translate", local_dir=f"{B}/bodhan_hf", allow_patterns=["*.json", "*.jinja", "*.safetensors", "tokenizer*", "*.model"]); print("BODHAN", p, flush=True)
P
log "done rc=$?"; df -h / | tail -1 >> $B/logs/download.log
