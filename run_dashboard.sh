#!/usr/bin/env bash
# Start the transcription dashboard (detached). Idempotent: refuses to start
# a second instance. Usage: ./run_dashboard.sh
cd "$(dirname "$0")"
if curl -s -m 2 -o /dev/null http://127.0.0.1:5003/alerts; then
  echo "already running on :5003"
  exit 0
fi
PY="$HOME/.pyenv/versions/3.10.12/envs/hindi_transcription/bin/python"
: "${TRANSCRIPTION_WORKERS:=2}"
: "${INGEST_BACKFILL_DAYS:=2}"
: "${RECORDER_BASE_URL:=http://192.168.39.7:5005}"
# Loosened fuzzy (experimental — "for now"): drop the first-letter guard and
# widen the length-gap so acronyms the broadcast says as a WORD match (HBL ->
# हबल "habal"). NOTE: the first-letter guard was measured to block ~58 junk
# alerts on the full keyword set — watch precision. Revert by removing these
# two lines (defaults: first-letter guard ON, len-diff 2).
: "${MATCHER_FUZZY_FIRST_LETTER:=0}"
: "${MATCHER_FUZZY_LEN_DIFF:=3}"
export TRANSCRIPTION_WORKERS INGEST_BACKFILL_DAYS RECORDER_BASE_URL
export MATCHER_FUZZY_FIRST_LETTER MATCHER_FUZZY_LEN_DIFF
mkdir -p Logs
setsid nohup "$PY" app.py >> Logs/dashboard.log 2>&1 < /dev/null &
echo "started (workers=$TRANSCRIPTION_WORKERS backfill=${INGEST_BACKFILL_DAYS}d, "\
"fuzzy: first_letter=$MATCHER_FUZZY_FIRST_LETTER len_diff=$MATCHER_FUZZY_LEN_DIFF) -> Logs/dashboard.log"
