#!/bin/bash
# Resume the bodhan-ai/indic-translate download (the first attempt stalled at 5.2 of 15.9 GB, 2026-11-14 ~17:40).
B=/home/mediaplanet/.cache/translate_bakeoff; PY=/home/mediaplanet/.pyenv/versions/intelli_search/bin/python
echo "$(date '+%F %T') bodhan resume" >> $B/logs/download.log
echo $$ > $B/logs/download_bodhan.pid
HF_HUB_DISABLE_XET=1 HF_HUB_DOWNLOAD_TIMEOUT=60 $PY -c "
from huggingface_hub import snapshot_download
print('BODHAN', snapshot_download('bodhan-ai/indic-translate', local_dir='$B/bodhan_hf', allow_patterns=['*.json', '*.jinja', '*.safetensors', 'tokenizer*', '*.model'], max_workers=4), flush=True)" >> $B/logs/download.log 2>&1
echo "$(date '+%F %T') bodhan done rc=$?" >> $B/logs/download.log
