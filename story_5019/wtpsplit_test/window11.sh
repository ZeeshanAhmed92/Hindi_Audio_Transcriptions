#!/bin/bash
# PLAN11 GPU window (user 2026-11-26: "stop the production and test"): stop :5014 + all services -> Gemma 4 12B llama-server
# on both GPUs -> smoke -> arms quote-regional, quote-english, num5-regional (10 hours each) -> EXIT trap restore:
# servers down, run_all.sh start, :5014 via start_story_engine.sh, slots failed meanwhile requeued. Launch with setsid.
W=/home/mediaplanet/.cache/wtpsplit_test; BK=/home/mediaplanet/.cache/translate_bakeoff; C=/home/mediaplanet/.cache/five_min_cards
APP=/home/mediaplanet/Projects/Hindi_Audio_Transcriptions
PYS=/home/mediaplanet/.pyenv/versions/intelli_search/bin/python; PYH=/home/mediaplanet/.pyenv/versions/hindi_transcription/bin/python
G12=$C/models/gemma-4-12b-it-qat-q4_0.gguf; LOG=$W/logs/window11.log; LANGS="Hindi English Gujarati Telugu Marathi Punjabi Kannada Tamil Bengali Odia"
log(){ echo "$(date '+%F %T') [w11] $*" >> $LOG; }
gpus(){ nvidia-smi --query-gpu=index,memory.used --format=csv,noheader | paste -sd' '; }
gpu_apps(){ nvidia-smi --query-compute-apps=pid,process_name --format=csv,noheader | grep -vE "soffice|rustdesk" | awk -F, '{print $1}' | paste -sd' '; }
port_pid(){ ss -ltnp | grep ":$1 " | grep -o "pid=[0-9]*" | cut -d= -f2 | head -1; }
servers_down(){ for p in "$@"; do P=$(port_pid $p); [ -n "$P" ] && kill $P; done; sleep 8; }
up(){ for i in $(seq 1 100); do curl -s -m 3 localhost:$1/health | grep -q ok && return 0; sleep 3; done; return 1; }
START=$(date '+%F %T'); T0=$(date +%s)
restore(){
  trap - EXIT TERM INT
  for p in $(pgrep -f "split11[.]py"); do kill $p; done
  servers_down 11480 11481
  (cd $APP && ./run_all.sh start >> $LOG 2>&1)
  log "restored: $(cd $APP && ./run_all.sh status 2>/dev/null | grep -cE ' up ') up"
  (cd $BK && ./start_story_engine.sh >> $LOG 2>&1)
  for i in $(seq 1 40); do curl -s -m 5 localhost:5014/api/health | grep -q reranker && break; sleep 5; done
  log "live :5014 health: $(curl -s -m 5 localhost:5014/api/health | grep -o '"reranker":"[a-z_]*"')"
  sleep 60
  IDS=$(cd $APP && $PYH -c "import db, json; print(json.dumps([r['id'] for r in db.query(\"SELECT id FROM slots WHERE status='error' AND updated_at >= '$START'\")]))")
  if [ "$IDS" != "[]" ]; then log "requeue $IDS: $(curl -s -m 60 -X POST localhost:5003/api/dash/jobs/requeue-failed -H 'Content-Type: application/json' -d "{\"slot_ids\": $IDS}" | cut -c1-120)"
  else log "no slot failed during the stop"; fi
  log "GPUs after restore: $(gpus); window $(( ($(date +%s) - T0) / 60 )) min"
}
[ -s $G12 ] && [ -s $W/trans.jsonl ] && [ -s $W/probs_sat-12l-sm_regional.json ] || { log "missing model / inputs -- nothing stopped"; exit 1; }
trap restore EXIT; trap 'log "stopped by signal"; exit 1' TERM INT
log "start; GPU apps: $(gpu_apps); GPUs $(gpus)"
P=$(port_pid 5014); [ -n "$P" ] && { kill $P; log "story engine $P stopped"; }
log "stopping all services"; (cd $APP && ./run_all.sh stop >> $LOG 2>&1)
for i in $(seq 1 100); do [ -z "$(gpu_apps)" ] && break; sleep 3; done
[ -n "$(gpu_apps)" ] && { log "GPU still busy after stop: $(gpu_apps) -- abort"; exit 1; }
log "GPUs free: $(gpus)"
(setsid $C/serve.sh 0 11480 $G12 16 98304 -ctk q8_0 -ctv q8_0 -ub 256 --kv-unified > $W/logs/llama_12b0.log 2>&1 < /dev/null &)
(setsid $C/serve.sh 1 11481 $G12 16 98304 -ctk q8_0 -ctv q8_0 -ub 256 --kv-unified > $W/logs/llama_12b1.log 2>&1 < /dev/null &)
up 11480 && up 11481 || { log "12B servers did not come up -- abort: $(grep -iE 'error|fail' $W/logs/llama_12b*.log | tail -1 | cut -c1-200)"; exit 1; }
log "12B up on both GPUs in $(( $(date +%s) - T0 )) s; GPUs $(gpus)"
for p in 11480 11481; do
  R=$(curl -s -m 120 localhost:$p/v1/chat/completions -H 'Content-Type: application/json' -d '{"messages":[{"role":"user","content":"Answer with one word: NEW or SAME. Is a cricket score after a flood report a NEW item?"}],"temperature":0,"max_tokens":5,"chat_template_kwargs":{"enable_thinking":false}}' | grep -o '"content":"[^"]*"' | head -1)
  [ -n "$R" ] || { log "smoke on $p FAILED -- abort"; exit 1; }; log "smoke $p: $R"
done
for ARM in quote-regional quote-english num5-regional; do
  t=$(date +%s)
  echo $LANGS | tr ' ' '\n' | timeout 1800 xargs -P 10 -I{} sh -c "cd $W && $PYS split11.py {} $ARM 11480,11481 3 >> $W/logs/split11_$ARM.log 2>&1"
  log "arm $ARM done in $(( $(date +%s) - t )) s: $(ls $W/seg11/*_$ARM.json 2>/dev/null | wc -l) of 10 hours; GPUs $(gpus)"
done
log "window end"
