#!/usr/bin/env bash
# Start the English ASR service (detached). Idempotent.
cd "$(dirname "$0")"
if curl -s -m 2 -o /dev/null http://127.0.0.1:${ENGLISH_ASR_PORT:-5006}/health; then
  echo "already running on :${ENGLISH_ASR_PORT:-5006}"
  exit 0
fi
setsid nohup .venv/bin/python app.py >> english_asr.log 2>&1 < /dev/null &
echo "started -> english_asr.log (first start downloads the model)"
