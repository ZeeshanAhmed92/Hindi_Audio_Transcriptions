#!/usr/bin/env bash
# Start the transcription dashboard (detached). Idempotent: refuses to start
# a second instance. Usage: ./run_dashboard.sh
cd "$(dirname "$0")"
if curl -s -m 2 -o /dev/null http://127.0.0.1:5003/alerts; then
  echo "already running on :5003"
  exit 0
fi
PY="$HOME/.pyenv/versions/nemo_trans/bin/python"
: "${TRANSCRIPTION_WORKERS:=2}"
: "${INGEST_BACKFILL_DAYS:=2}"
export TRANSCRIPTION_WORKERS INGEST_BACKFILL_DAYS
mkdir -p Logs
setsid nohup "$PY" app.py >> Logs/dashboard.log 2>&1 < /dev/null &
echo "started (workers=$TRANSCRIPTION_WORKERS backfill=${INGEST_BACKFILL_DAYS}d) -> Logs/dashboard.log"
