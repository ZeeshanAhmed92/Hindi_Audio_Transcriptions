#!/usr/bin/env bash
# Start the transcription dashboard (detached). Idempotent: refuses to start
# a second instance. Usage: ./run_dashboard.sh
cd "$(dirname "$0")"
if curl -s -m 2 -o /dev/null http://127.0.0.1:5003/alerts; then
  echo "already running on :5003"
  exit 0
fi
PY="$HOME/.pyenv/versions/3.10.12/envs/hindi_transcription/bin/python"
# Requested worker count; the governor lowers it to whatever fits in VRAM at
# startup (12 GB card + batch 4 -> 4 workers) and logs the arithmetic. It then
# keeps ~80% of them busy, backing off automatically if GPU, RAM, CPU or disk
# come under pressure. Set INGEST_MAX_INFLIGHT only to force a hard cap.
: "${TRANSCRIPTION_WORKERS:=5}"
: "${INGEST_BACKFILL_DAYS:=2}"
: "${RECORDER_BASE_URL:=http://192.168.39.7:5005}"
# Decode path. mem feeds samples straight to the model instead of writing a wav
# per chunk; batch 4 decodes four chunks per call. Both were A/B'd against the
# one-chunk-per-file path and produced byte-identical transcripts, for ~2.2x.
# Batch 8 is no faster than 4 and costs a worker's worth of VRAM, so 4 it is.
: "${ASR_FEED:=mem}"
: "${ASR_BATCH:=4}"
# Loosened fuzzy (experimental — "for now"): drop the first-letter guard and
# widen the length-gap so acronyms the broadcast says as a WORD match (HBL ->
# हबल "habal"). NOTE: the first-letter guard was measured to block ~58 junk
# alerts on the full keyword set — watch precision. Revert by removing these
# two lines (defaults: first-letter guard ON, len-diff 2).
: "${MATCHER_FUZZY_FIRST_LETTER:=0}"
: "${MATCHER_FUZZY_LEN_DIFF:=3}"
export TRANSCRIPTION_WORKERS INGEST_BACKFILL_DAYS RECORDER_BASE_URL
export ASR_FEED ASR_BATCH
export MATCHER_FUZZY_FIRST_LETTER MATCHER_FUZZY_LEN_DIFF
mkdir -p Logs
setsid nohup "$PY" app.py >> Logs/dashboard.log 2>&1 < /dev/null &
echo "started (workers<=$TRANSCRIPTION_WORKERS feed=$ASR_FEED batch=$ASR_BATCH "\
"backfill=${INGEST_BACKFILL_DAYS}d, "\
"fuzzy: first_letter=$MATCHER_FUZZY_FIRST_LETTER len_diff=$MATCHER_FUZZY_LEN_DIFF) -> Logs/dashboard.log"
echo "queue UI: http://127.0.0.1:5003/queue"
