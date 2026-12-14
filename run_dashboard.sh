#!/usr/bin/env bash
# Start the transcription dashboard (detached). Idempotent: refuses to start
# a second instance. Usage: ./run_dashboard.sh
cd "$(dirname "$0")"
# API keys live in .env (gitignored) — this script is tracked, so a key pasted
# here would be committed. set -a exports everything the file defines.
set -a; [ -f .env ] && . ./.env; set +a
if curl -s -m 2 -o /dev/null http://127.0.0.1:5003/alerts; then
  echo "already running on :5003"
  exit 0
fi

# Postgres is the database, and unlike the SQLite file it replaced it is a
# SERVER that has to be running first. It is a user-owned cluster with no
# systemd unit (that would need root), so nothing else would start it after a
# reboot — starting it here means this stays the single command to run, and the
# app can never come up pointed at a database that is down.
./scripts/pg_setup.sh start >/dev/null 2>&1 || true
for i in $(seq 1 20); do
  "${PGBIN:-/usr/lib/postgresql/12/bin}/pg_isready" \
      -h "${PGROOT:-$HOME/pg_hindi_test}" -p "${PGPORT:-5433}" -q && break
  sleep 1
done
if ! "${PGBIN:-/usr/lib/postgresql/12/bin}/pg_isready" \
      -h "${PGROOT:-$HOME/pg_hindi_test}" -p "${PGPORT:-5433}" -q; then
  echo "postgres did not come up — refusing to start the app" >&2
  echo "  check: ~/pg_hindi_test/server.log" >&2
  echo "  then:  ./scripts/pg_setup.sh start" >&2
  exit 1
fi
echo "postgres ready on ${PGPORT:-5433}"

PY="$HOME/.pyenv/versions/3.10.12/envs/hindi_transcription/bin/python"
# Requested worker count; the governor lowers it to whatever fits in VRAM at
# startup (12 GB card + batch 4 -> 4 workers) and logs the arithmetic. Set to 4
# to match what actually fits, so the startup line stops reporting a request it
# then overrides. NOTE: the 2560 MiB/worker the governor budgets is ~1.8x the
# 1456 MiB a worker was measured to hold while decoding, so 5 would in fact fit
# if ASR_WORKER_VRAM_MIB were lowered to ~1536.
: "${TRANSCRIPTION_WORKERS:=4}"
# Fraction of workers kept busy. 1.0 = run all four at once, which is the
# single biggest wall-clock lever: a 55-slot job measured 2.86 of 4 busy at the
# 0.80 default (base_target 3) and packs to 4 here (1979s -> ~1450s ideal).
# The 20% util 0.80 held back was the shock absorber for stalls; the governor's
# circuit breakers (VRAM/RAM/load/disk floors) still apply and will throttle
# in-flight work under pressure, so this is less safety margin, not none.
: "${ASR_TARGET_UTIL:=1.0}"
: "${INGEST_BACKFILL_DAYS:=2}"
: "${RECORDER_BASE_URL:=http://192.168.39.7:5005}"
# Which engine decodes the non-English languages.
#   indic  one multilingual indic-transcribe-core behind the service on :5007
#   nemo   the per-language IndicConformer .nemo files, loaded in each worker
# Set to nemo and restart to roll back; no code change is involved, but the
# .nemo files were deleted from ./Models 2026-10-19 and must be re-downloaded
# first (app.py refuses to start on nemo without them). ASR_FEED and
# ASR_BATCH below apply to the nemo path only — the service does its own
# pause-splitting and batching.
: "${ASR_ENGINE:=indic}"
: "${INDIC_ASR_URL:=http://127.0.0.1:5007}"
# Decode path. mem feeds samples straight to the model instead of writing a wav
# per chunk; batch 4 decodes four chunks per call. Both were A/B'd against the
# one-chunk-per-file path and produced byte-identical transcripts, for ~2.2x.
# Batch 8 is no faster than 4 and costs a worker's worth of VRAM, so 4 it is.
: "${ASR_FEED:=mem}"
: "${ASR_BATCH:=4}"
# Chunk window / overlap. Overlap 7 -> 5 widens the step 13 -> 15 s and cuts
# ~13% of the chunks (277 -> 240 on a 1-hour slot), for a proportional drop in
# decode time. The overlap is the merge's only context for stitching a word a
# window split, and 7 s was what stopped the boundary word-dropping, so this
# trades some boundary fidelity for speed — and a dropped word is a dropped
# keyword alert. Revert to 7 if alert recall regresses.
: "${ASR_OVERLAP_SEC:=5}"
# Loosened fuzzy (experimental — "for now"): drop the first-letter guard and
# widen the length-gap so acronyms the broadcast says as a WORD match (HBL ->
# हबल "habal"). NOTE: the first-letter guard was measured to block ~58 junk
# alerts on the full keyword set — watch precision. Revert by removing these
# two lines (defaults: first-letter guard ON, len-diff 2).
: "${MATCHER_FUZZY_FIRST_LETTER:=0}"
: "${MATCHER_FUZZY_LEN_DIFF:=3}"
export TRANSCRIPTION_WORKERS INGEST_BACKFILL_DAYS RECORDER_BASE_URL
export ASR_ENGINE INDIC_ASR_URL
export ASR_FEED ASR_BATCH ASR_OVERLAP_SEC ASR_TARGET_UTIL
export MATCHER_FUZZY_FIRST_LETTER MATCHER_FUZZY_LEN_DIFF
mkdir -p Logs
setsid nohup "$PY" app.py >> Logs/dashboard.log 2>&1 < /dev/null &
echo "started (workers<=$TRANSCRIPTION_WORKERS util=$ASR_TARGET_UTIL feed=$ASR_FEED "\
"batch=$ASR_BATCH overlap=${ASR_OVERLAP_SEC}s backfill=${INGEST_BACKFILL_DAYS}d, "\
"fuzzy: first_letter=$MATCHER_FUZZY_FIRST_LETTER len_diff=$MATCHER_FUZZY_LEN_DIFF) -> Logs/dashboard.log"
echo "queue UI: http://127.0.0.1:5003/queue"
