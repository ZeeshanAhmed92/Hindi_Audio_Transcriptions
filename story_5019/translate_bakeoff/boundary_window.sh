#!/bin/bash
# Chunk-edge translation test on BOTH free GPUs (user 2026-11-15: "use both gpus"). Stops the story engine + all
# services, Sarvam on each GPU (16 at a time), runs boundary_test.py, EXIT trap: services back, story engine on :5014
# (14 Nov stories), slots that failed meanwhile requeued. Stop early: kill the PID in logs/boundary_window.pid.
B=/home/mediaplanet/.cache/translate_bakeoff; C=/home/mediaplanet/.cache/five_min_cards
APP=/home/mediaplanet/Projects/Hindi_Audio_Transcriptions
PYS=/home/mediaplanet/.pyenv/versions/intelli_search/bin/python; PYH=/home/mediaplanet/.pyenv/versions/hindi_transcription/bin/python
LOG=$B/logs/boundary_window.log; export CUDA_DEVICE_ORDER=PCI_BUS_ID HF_HUB_OFFLINE=1
SARVAM=$B/models/sarvam-translate.Q8_0.gguf
echo $$ > $B/logs/boundary_window.pid
log(){ echo "$(date '+%F %T') $*" >> $LOG; }
gpus(){ nvidia-smi --query-gpu=index,memory.used --format=csv,noheader | paste -sd' '; }
gpu_apps(){ nvidia-smi --query-compute-apps=pid,process_name --format=csv,noheader | grep -vE "soffice|rustdesk" | awk -F, '{print $1}' | paste -sd' '; }
port_pid(){ ss -ltnp | grep ":$1 " | grep -o "pid=[0-9]*" | cut -d= -f2; }
servers_up(){ for p in "$@"; do for i in $(seq 1 100); do curl -s -m 3 localhost:$p/health | grep -q ok && break; sleep 3; done; curl -s -m 3 localhost:$p/health | grep -q ok || return 1; done; }
servers_down(){ for p in "$@"; do P=$(port_pid $p); [ -n "$P" ] && kill $P; done; sleep 5; }
START=$(date '+%F %T'); T0=$(date +%s)
restore(){
  trap - EXIT TERM INT
  for p in $(pgrep -f "^$PYS boundary_test.py"); do kill $p; done
  servers_down 11460 11461
  (cd $APP && ./run_all.sh start >> $LOG 2>&1)
  log "restored: $(cd $APP && ./run_all.sh status 2>/dev/null | grep -cE ' up ') up"
  (cd $B && CUDA_VISIBLE_DEVICES=0 STORY_INDEX_DIR=$B/clips_nov14/stories/index STORY_COVERAGE="14 Nov 2026 8-10 AM, 1-2 PM, 6-8 PM, 39 channels, 5-min clips: Sarvam English stories split by Gemma 4 12B" setsid nohup $PYS story_engine.py > $B/logs/story_engine.log 2>&1 < /dev/null &)
  for i in $(seq 1 60); do curl -s -m 3 localhost:5014/api/health | grep -q '"ok"' && break; sleep 5; done
  log "story engine $(curl -s -m 3 localhost:5014/api/health | grep -q '"ok"' && echo up || echo 'NOT up') on :5014"
  sleep 60
  IDS=$(cd $APP && $PYH -c "import db, json; print(json.dumps([r['id'] for r in db.query(\"SELECT id FROM slots WHERE status='error' AND updated_at >= '$START'\")]))")
  if [ "$IDS" != "[]" ]; then
    log "requeue $IDS: $(curl -s -m 60 -X POST localhost:5003/api/dash/jobs/requeue-failed -H 'Content-Type: application/json' -d "{\"slot_ids\": $IDS}" | cut -c1-120)"
  else log "no slot failed during the stop"; fi
  log "GPUs after restore: $(gpus); window $(( ($(date +%s) - T0) / 60 )) min"
}
trap restore EXIT
trap 'log "stopped by signal"; exit 1' TERM INT

log "start; GPU apps: $(gpu_apps)"
P=$(port_pid 5014); [ -n "$P" ] && kill $P && log "story engine $P stopped"
log "stopping all services"; (cd $APP && ./run_all.sh stop >> $LOG 2>&1)
for i in $(seq 1 100); do [ -z "$(gpu_apps)" ] && break; sleep 3; done
[ -n "$(gpu_apps)" ] && { log "GPU still busy after stop: $(gpu_apps) -- abort"; exit 1; }
log "GPUs free: $(gpus)"
(setsid $C/serve.sh 0 11460 $SARVAM 16 49152 -ctk q8_0 -ctv q8_0 > $B/logs/llama_bw_sarvam0.log 2>&1 &)
(setsid $C/serve.sh 1 11461 $SARVAM 16 49152 -ctk q8_0 -ctv q8_0 > $B/logs/llama_bw_sarvam1.log 2>&1 &)
servers_up 11460 11461 || { log "sarvam servers did not come up"; exit 1; }
log "sarvam up; GPUs $(gpus)"; t=$(date +%s)
(cd $B && $PYS boundary_test.py 11460,11461 32 >> $LOG 2>&1)
log "TEST $(( $(date +%s) - t )) s"
