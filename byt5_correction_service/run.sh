#!/usr/bin/env bash
# Start the ByT5 Hindi ASR-correction service (detached). Idempotent.
cd "$(dirname "$0")"
if curl -s -m 2 -o /dev/null http://127.0.0.1:${BYT5_CORRECTION_PORT:-5007}/health; then
  echo "already running on :${BYT5_CORRECTION_PORT:-5007}"
  exit 0
fi
setsid nohup .venv/bin/python app.py >> byt5_correction.log 2>&1 < /dev/null &
echo "started -> byt5_correction.log"
