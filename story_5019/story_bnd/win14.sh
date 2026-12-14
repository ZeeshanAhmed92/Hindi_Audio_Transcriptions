#!/bin/bash
# PLAN14 test 2 window (user 2026-11-29: "yes do test 1 and test 2 both, stop the production"). All services stopped;
# 1) Gemma 4 31B teacher cuts for 28 Nov hour 20 Telugu/Kannada/Tamil/English (teach28.py, both GPUs, ~88 min);
# 2) bnd.py data; 3) train xlm-roberta-base on GPU 0 and MuRIL on GPU 1 at once; 4) pick on dev, score the gold hours once,
# speed on all 192 28 Nov slot-hours; EXIT trap: production back (run_all.sh start, :5014 via start_story_engine.sh = as before),
# failed slots since the stop requeued.  Launch: setsid ./win14.sh   Stop early: kill $(cat logs/win14.pid) (restore runs).
S=/home/mediaplanet/.cache/story_bnd; BK=/home/mediaplanet/.cache/translate_bakeoff; C=/home/mediaplanet/.cache/five_min_cards
APP=/home/mediaplanet/Projects/Hindi_Audio_Transcriptions; M=$C/models; G31=$M/gemma-4-31B_q4_0-it.gguf
PYS=/home/mediaplanet/.pyenv/versions/intelli_search/bin/python; PYH=/home/mediaplanet/.pyenv/versions/hindi_transcription/bin/python
LOG=$S/logs/win14.log; echo $$ > $S/logs/win14.pid; cd $S
export CUDA_DEVICE_ORDER=PCI_BUS_ID HF_HUB_OFFLINE=1 PYTHONUTF8=1
log(){ echo "$(date '+%F %T') [w14] $*" >> $LOG; }
gpus(){ nvidia-smi --query-gpu=index,memory.used --format=csv,noheader | paste -sd' '; }
gpu_apps(){ nvidia-smi --query-compute-apps=pid,process_name --format=csv,noheader | grep -vE "soffice|rustdesk" | awk -F, '{print $1}' | paste -sd' '; }
port_pid(){ ss -ltnp | grep ":$1 " | grep -o "pid=[0-9]*" | cut -d= -f2 | head -1; }
servers_down(){ for p in "$@"; do P=$(port_pid $p); [ -n "$P" ] && kill $P; done; sleep 10; }
up(){ for i in $(seq 1 ${2:-100}); do curl -s -m 3 localhost:$1/health | grep -q ok && return 0; P=$(port_pid $1); [ -z "$P" ] && [ $i -gt 20 ] && return 1; sleep 3; done; return 1; }
smoke(){ R=$(curl -s -m 300 localhost:$1/v1/chat/completions -H 'Content-Type: application/json' -d '{"messages":[{"role":"user","content":"Answer with one word: positive, negative or neutral. A flood destroyed 200 homes."}],"temperature":0,"max_tokens":20,"chat_template_kwargs":{"enable_thinking":false}}' | grep -o '"content":"[^"]*"' | head -1); [ -n "$R" ] && [ "$R" != '"content":""' ] && { log "smoke $1: $R"; return 0; }; log "smoke $1 FAILED"; return 1; }
START=$(date '+%F %T')
restore(){
  trap - EXIT TERM INT
  for p in $(pgrep -f "teach28[.]py") $(pgrep -f "bnd[.]py"); do kill $p; done
  servers_down 11490
  echo "{\"stage\": \"production_down\", \"wall_s\": $(( $(date +%s) - $(date -d "$START" +%s) )), \"start\": \"$START\", \"end\": \"$(date '+%F %T')\"}" >> $S/timing.jsonl
  (cd $APP && ./run_all.sh start >> $LOG 2>&1)
  log "restored: $(cd $APP && ./run_all.sh status 2>/dev/null | grep -cE ' up ') up"
  (cd $BK && ./start_story_engine.sh >> $LOG 2>&1)
  for i in $(seq 1 60); do curl -s -m 5 localhost:5014/api/health | grep -q reranker && break; sleep 5; done
  log "live :5014: $(curl -s -m 5 localhost:5014/api/health | $PYS -c 'import json,sys; d=json.load(sys.stdin); print(d["stories"], "stories, parts", d.get("parts"), "|", d["coverage"][:60])' 2>&1)"
  sleep 60
  IDS=$(cd $APP && $PYH -c "import db, json; print(json.dumps([r['id'] for r in db.query(\"SELECT id FROM slots WHERE status='error' AND updated_at >= '$START'\")]))")
  if [ "$IDS" != "[]" ]; then log "requeue $IDS: $(curl -s -m 60 -X POST localhost:5003/api/dash/jobs/requeue-failed -H 'Content-Type: application/json' -d "{\"slot_ids\": $IDS}" | cut -c1-120)"
  else log "no slot failed during the stop"; fi
  log "GPUs after restore: $(gpus); production was down $(( ($(date +%s) - $(date -d "$START" +%s)) / 60 )) min"
}
trap restore EXIT; trap 'log "stopped by signal"; exit 1' TERM INT
log "start; GPU apps: $(gpu_apps); GPUs $(gpus)"
P=$(port_pid 5014); [ -n "$P" ] && { kill $P; log "story engine $P stopped"; }
log "stopping all services"; (cd $APP && ./run_all.sh stop >> $LOG 2>&1)
for i in $(seq 1 100); do [ -z "$(gpu_apps)" ] && break; sleep 3; done
[ -n "$(gpu_apps)" ] && { log "GPU still busy after stop: $(gpu_apps) -- abort"; exit 1; }

# ---- 1: 31B teacher cuts, 28 Nov hour 20, te/kn/ta/en (39 slot-hours) -- same server setup as window28
(setsid $C/serve.sh 0,1 11490 $G31 4 32768 -ctk q8_0 -ctv q8_0 -ub 256 --kv-unified > $S/logs/llama_31b_teacher.log 2>&1 < /dev/null &)
up 11490 150 && smoke 11490 || { log "31B did not come up -- abort"; exit 1; }
log "31B up; GPUs $(gpus)"; t=$(date +%s)
timeout 10800 $PYS teach28.py 11490 8 20 >> $S/logs/teach28.log 2>&1
log "teacher exit $? in $(( $(date +%s) - t )) s: $(ls teacher/*.json 2>/dev/null | wc -l) of 39 slots; $(tail -1 $S/logs/teach28.log | cut -c1-200)"
servers_down 11490
for i in $(seq 1 60); do [ -z "$(gpu_apps)" ] && break; sleep 3; done

# ---- 2-4: data, train both encoders at once, pick on dev, gold once, speed
$PYS bnd.py data >> $S/logs/bnd.log 2>&1; log "$(grep ' data:' $S/logs/bnd.log | tail -1 | cut -c1-300)"
t=$(date +%s)
CUDA_VISIBLE_DEVICES=0 $PYS bnd.py train xlmr 0 > $S/logs/train_xlmr.log 2>&1 &
CUDA_VISIBLE_DEVICES=1 $PYS bnd.py train muril 0 > $S/logs/train_muril.log 2>&1 &
wait
log "training done in $(( $(date +%s) - t )) s: $(grep -h ' dev ' $S/logs/train_*.log | cut -c1-220 | paste -sd'|')"
$PYS bnd.py pick >> $S/logs/bnd.log 2>&1; log "$(tail -1 $S/logs/bnd.log | cut -c1-300)"
CUDA_VISIBLE_DEVICES=0 $PYS bnd.py gold 0 >> $S/logs/bnd.log 2>&1; cat $S/gold_score.txt >> $LOG
CUDA_VISIBLE_DEVICES=0 $PYS bnd.py speed 0 >> $S/logs/bnd.log 2>&1; log "$(tail -1 $S/logs/bnd.log | cut -c1-300)"
log "test 2 done"
