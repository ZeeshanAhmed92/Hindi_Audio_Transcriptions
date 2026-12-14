#!/bin/bash
# 12B judge on BOTH free GPUs (user 2026-11-16 01:2x: "free gpus then test"): stop the partial 12B (:11471), the :5014
# story engine and all services -> Gemma 4 12B one llama-server per GPU -> judge_wide.py (POOL=20) -> EXIT trap: judge
# servers down, services back, story engine back with its 11-15 switches, slots that failed meanwhile requeued.
# Launch with setsid (run_all.sh stop reaps orphans by command line). Log: up_check/window.log
B=/home/mediaplanet/.cache/translate_bakeoff; C=/home/mediaplanet/.cache/five_min_cards; U=$B/up_check
APP=/home/mediaplanet/Projects/Hindi_Audio_Transcriptions
PYS=/home/mediaplanet/.pyenv/versions/intelli_search/bin/python; PYH=/home/mediaplanet/.pyenv/versions/hindi_transcription/bin/python
G12=$C/models/gemma-4-12b-it-qat-q4_0.gguf
LOG=$U/window.log; export CUDA_DEVICE_ORDER=PCI_BUS_ID
log(){ echo "$(date '+%F %T') $*" >> $LOG; }
gpu_apps(){ nvidia-smi --query-compute-apps=pid,process_name --format=csv,noheader | grep -vE "soffice|rustdesk" | awk -F, '{print $1}' | paste -sd' '; }
port_pid(){ ss -ltnp | grep ":$1 " | grep -o "pid=[0-9]*" | cut -d= -f2 | head -1; }
servers_up(){ for p in "$@"; do for i in $(seq 1 100); do curl -s -m 3 localhost:$p/health | grep -q ok && break; sleep 3; done; curl -s -m 3 localhost:$p/health | grep -q ok || return 1; done; }
servers_down(){ for p in "$@"; do P=$(port_pid $p); [ -n "$P" ] && kill $P; done; sleep 5; }
START=$(date '+%F %T'); T0=$(date +%s)
restore(){
  trap - EXIT TERM INT
  for p in $(pgrep -f "judge_wide[.]py"); do kill $p; done
  servers_down 11460 11461 11471
  (cd $APP && ./run_all.sh start >> $LOG 2>&1)
  log "restored: $(cd $APP && ./run_all.sh status 2>/dev/null | grep -cE ' up ') up"
  (cd $B && CUDA_VISIBLE_DEVICES=0 HF_HUB_OFFLINE=1 STORY_INDEX_DIR=$B/clips_nov14/stories/index STORY_QCLEAN=1 STORY_WORDNET=1 \
     STORY_COVERAGE="14 Nov 2026 8-10 AM, 1-2 PM, 6-8 PM, 39 channels, 5-min clips: Sarvam English stories split by Gemma 4 12B" \
     setsid nohup $PYS story_engine.py > $B/logs/story_engine.log 2>&1 < /dev/null &)
  for i in $(seq 1 60); do curl -s -m 3 localhost:5014/api/health | grep -q '"ok"' && break; sleep 5; done
  log "story engine $(curl -s -m 3 localhost:5014/api/health | grep -q '"ok"' && echo up || echo 'NOT up') on :5014"
  sleep 60
  IDS=$(cd $APP && $PYH -c "import db, json; print(json.dumps([r['id'] for r in db.query(\"SELECT id FROM slots WHERE status='error' AND updated_at >= '$START'\")]))")
  if [ "$IDS" != "[]" ]; then
    log "requeue $IDS: $(curl -s -m 60 -X POST localhost:5003/api/dash/jobs/requeue-failed -H 'Content-Type: application/json' -d "{\"slot_ids\": $IDS}" | cut -c1-120)"
  else
    log "no slot failed during the stop"
  fi
  log "GPUs after restore: $(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader | paste -sd' '); window $(( ($(date +%s) - T0) / 60 )) min"
}
[ -s $G12 ] || { log "no $G12 -- nothing stopped"; exit 1; }
trap restore EXIT TERM INT

log "start; GPU apps: $(gpu_apps)"
servers_down 11471
P=$(port_pid 5014); [ -n "$P" ] && { kill $P; log "story engine $P stopped"; }
log "stopping all services"; (cd $APP && ./run_all.sh stop >> $LOG 2>&1)
for i in $(seq 1 100); do [ -z "$(gpu_apps)" ] && break; sleep 3; done
[ -n "$(gpu_apps)" ] && { log "GPU still busy after stop: $(gpu_apps) -- abort"; exit 1; }
log "GPUs free: $(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader | paste -sd' ')"

(setsid $C/serve.sh 0 11460 $G12 8 16384 -ctk q8_0 -ctv q8_0 > $B/logs/llama_judge12b_gpu0.log 2>&1 &)
(setsid $C/serve.sh 1 11461 $G12 8 16384 -ctk q8_0 -ctv q8_0 > $B/logs/llama_judge12b_gpu1.log 2>&1 &)
if servers_up 11460 11461; then
  log "12B up on both GPUs: $(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader | paste -sd' ')"
  t=$(date +%s); (cd $U && POOL=20 timeout 2400 $PYS judge_wide.py 11460,11461 16 > $U/judge_wide.log 2>&1)
  log "judge done in $(( $(date +%s) - t )) s: $(grep -c . $U/judge_wide.log) log lines"
else
  log "12B servers did not come up -- see logs/llama_judge12b_gpu*.log"
fi
log "window work done"
