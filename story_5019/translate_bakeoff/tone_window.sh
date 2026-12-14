#!/bin/bash
# Alerts tone test window (user 2026-11-15: "stop services, use 12B model as we are already using it at time of story
# splitting"). Stops ONLY the Indian-language speech-to-text (:5007, GPU 1) -- the dashboard / Alerts / keyword services
# must stay up for the Alerts page -- runs Gemma 4 12B fully on GPU 1 and the tone service on :5016.
# Ends after LIMIT_MIN (default 90) or when killed (PID in logs/tone_window.pid). EXIT trap: indic back, failed slots
# requeued, 12B restarted partly on GPU 1 (22 layers) beside the speech-to-text so the tone chips keep working (slower).
B=/home/mediaplanet/.cache/translate_bakeoff; C=/home/mediaplanet/.cache/five_min_cards
APP=/home/mediaplanet/Projects/Hindi_Audio_Transcriptions
PYS=/home/mediaplanet/.pyenv/versions/intelli_search/bin/python; PYH=/home/mediaplanet/.pyenv/versions/hindi_transcription/bin/python
LOG=$B/logs/tone_window.log; export CUDA_DEVICE_ORDER=PCI_BUS_ID
G12=$C/models/gemma-4-12b-it-qat-q4_0.gguf; LLM=11482; LIMIT_MIN=${LIMIT_MIN:-90}
echo $$ > $B/logs/tone_window.pid
log(){ echo "$(date '+%F %T') $*" >> $LOG; }
gpus(){ nvidia-smi --query-gpu=index,memory.used --format=csv,noheader | paste -sd' '; }
port_pid(){ ss -ltnp | grep ":$1 " | grep -o "pid=[0-9]*" | cut -d= -f2; }
up(){ for i in $(seq 1 100); do curl -s -m 3 localhost:$1/health | grep -q ok && return 0; sleep 3; done; return 1; }
START=$(date '+%F %T')
tone_service(){   # (re)start the tone service on :5016 against the 12B on $LLM
  P=$(port_pid 5016); [ -n "$P" ] && kill $P && sleep 2
  (cd $B && TONE_LLM_PORT=$LLM TONE_MODEL="Gemma 4 12B" TONE_WORKERS=$1 setsid nohup $PYS tone_service.py > $B/logs/tone_service.log 2>&1 < /dev/null &)
  for i in $(seq 1 30); do curl -s -m 3 localhost:5016/api/health | grep -q '"ok"' && break; sleep 1; done
  log "tone service: $(curl -s -m 3 localhost:5016/api/health)"
}
restore(){
  trap - EXIT TERM INT
  P=$(port_pid $LLM); [ -n "$P" ] && kill $P; sleep 5
  (cd $APP && ./run_all.sh start indic >> $LOG 2>&1)
  log "indic: $(curl -s -m 5 localhost:5007/health | cut -c1-60)"
  (setsid $C/serve.sh 1 $LLM $G12 4 16384 -ngl 22 -ctk q8_0 -ctv q8_0 > $B/logs/llama_tone_12b_partial.log 2>&1 &)
  up $LLM && log "12B back partly on GPU 1 (22 layers) beside the speech-to-text" || log "12B partial did NOT come up"
  tone_service 4
  sleep 30
  IDS=$(cd $APP && $PYH -c "import db, json; print(json.dumps([r['id'] for r in db.query(\"SELECT id FROM slots WHERE status='error' AND updated_at >= '$START'\")]))")
  if [ "$IDS" != "[]" ]; then
    log "requeue $IDS: $(curl -s -m 60 -X POST localhost:5003/api/dash/jobs/requeue-failed -H 'Content-Type: application/json' -d "{\"slot_ids\": $IDS}" | cut -c1-120)"
  else log "no slot failed during the window"; fi
  log "GPUs after restore: $(gpus)"
}
trap restore EXIT
trap 'log "stopped by signal"; exit 0' TERM INT

log "start; GPUs $(gpus)"
(cd $APP && ./run_all.sh stop indic >> $LOG 2>&1)
for i in $(seq 1 40); do [ -z "$(port_pid 5007)" ] && break; sleep 3; done; sleep 5
log "indic stopped; GPUs $(gpus)"
(setsid $C/serve.sh 1 $LLM $G12 8 32768 -ctk q8_0 -ctv q8_0 -ub 256 --kv-unified > $B/logs/llama_tone_12b.log 2>&1 &)
up $LLM || { log "12B did not come up"; exit 1; }
log "12B fully on GPU 1; GPUs $(gpus)"
tone_service 8
for i in $(seq 1 $((LIMIT_MIN * 6))); do sleep 10; done
log "time limit $LIMIT_MIN min reached"
