#!/usr/bin/env bash
# Start the Indic ASR service (detached). Idempotent.
cd "$(dirname "$0")"
if curl -s -m 2 -o /dev/null http://127.0.0.1:${INDIC_ASR_PORT:-5007}/health; then
  echo "already running on :${INDIC_ASR_PORT:-5007}"
  exit 0
fi
setsid nohup .venv/bin/python app.py >> ../Logs/indic_asr.log 2>&1 < /dev/null &
echo "started -> Logs/indic_asr.log (first start downloads ~4.9 GB)"
