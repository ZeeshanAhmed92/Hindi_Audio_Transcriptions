#!/bin/bash
# 5-min clip pipeline benchmark, 14 Nov 2026 hours 08, 09, 13, 18, 19, every channel we get (user 2026-11-15 00:10).
# Production is ALREADY stopped (since 2026-11-14 20:53, the 31 Oct/1 Nov run). Stages, each with both GPUs:
#   per hour: fetch + cut into 5-min clips -> ASR tick by tick (indic + english services only, live layout)
#   Sarvam translate tick by tick -> 12B split tick by tick -> assemble -> 12B tone/category tags -> story index
# EXIT trap: all services back, story engine on :5014 on the 14 Nov stories (card engine if no index), failed slots
# since the first stop requeued. Stop early: kill the PID in logs/nov14_run.pid. Launch with setsid.
B=/home/mediaplanet/.cache/translate_bakeoff; C=/home/mediaplanet/.cache/five_min_cards
APP=/home/mediaplanet/Projects/Hindi_Audio_Transcriptions; O=$B/clips_nov14
PYS=/home/mediaplanet/.pyenv/versions/intelli_search/bin/python; PYH=/home/mediaplanet/.pyenv/versions/hindi_transcription/bin/python
LOG=$B/logs/nov14_run.log; export CUDA_DEVICE_ORDER=PCI_BUS_ID HF_HUB_OFFLINE=1
SARVAM=$B/models/sarvam-translate.Q8_0.gguf; G12=$C/models/gemma-4-12b-it-qat-q4_0.gguf
echo $$ > $B/logs/nov14_run.pid
log(){ echo "$(date '+%F %T') $*" >> $LOG; }
gpus(){ nvidia-smi --query-gpu=index,memory.used --format=csv,noheader | paste -sd' '; }
gpu_apps(){ nvidia-smi --query-compute-apps=pid,process_name --format=csv,noheader | grep -vE "soffice|rustdesk" | awk -F, '{print $1}' | paste -sd' '; }
port_pid(){ ss -ltnp | grep ":$1 " | grep -o "pid=[0-9]*" | cut -d= -f2; }
servers_up(){ for p in "$@"; do for i in $(seq 1 100); do curl -s -m 3 localhost:$p/health | grep -q ok && break; sleep 3; done; curl -s -m 3 localhost:$p/health | grep -q ok || return 1; done; }
servers_down(){ for p in "$@"; do P=$(port_pid $p); [ -n "$P" ] && kill $P; done; sleep 5; }
START='2026-11-14 20:50:00'; T0=$(date +%s)
stage(){ local t=$(date +%s); "$@" >> $LOG 2>&1; local rc=$?; log "  $* -> rc $rc, $(( $(date +%s) - t )) s"; return $rc; }
restore(){
  trap - EXIT TERM INT
  for p in $(pgrep -f "^$PYS clippipe.py") $(pgrep -f "^$PYS story_index.py"); do kill $p; done
  servers_down 11460 11461 11462 11463
  (cd $APP && ./run_all.sh start >> $LOG 2>&1)
  log "restored: $(cd $APP && ./run_all.sh status 2>/dev/null | grep -cE ' up ') up"
  if [ -s $O/stories/index/meta.json ]; then
    (cd $B && CUDA_VISIBLE_DEVICES=0 STORY_INDEX_DIR=$O/stories/index setsid nohup $PYS story_engine.py > $B/logs/story_engine.log 2>&1 < /dev/null &)
    for i in $(seq 1 60); do curl -s -m 3 localhost:5014/api/health | grep -q '"ok"' && break; sleep 5; done
    log "story engine (14 Nov stories) $(curl -s -m 3 localhost:5014/api/health | grep -q '"ok"' && echo up || echo 'NOT up') on :5014"
  else
    $C/engine_up_v13b.sh; log "no story index: card engine back on :5014"
  fi
  sleep 60
  IDS=$(cd $APP && $PYH -c "import db, json; print(json.dumps([r['id'] for r in db.query(\"SELECT id FROM slots WHERE status='error' AND updated_at >= '$START'\")]))")
  if [ "$IDS" != "[]" ]; then
    log "requeue $IDS: $(curl -s -m 60 -X POST localhost:5003/api/dash/jobs/requeue-failed -H 'Content-Type: application/json' -d "{\"slot_ids\": $IDS}" | cut -c1-120)"
  else log "no slot failed during the stop"; fi
  log "GPUs after restore: $(gpus); window $(( ($(date +%s) - T0) / 60 )) min"
}
trap restore EXIT
trap 'log "stopped by signal"; exit 1' TERM INT

log "start; GPU apps: $(gpu_apps); GPUs $(gpus)"
[ -n "$(gpu_apps)" ] && { log "GPU busy -- abort"; exit 1; }
cd $B

# 1. ASR: only the two speech-to-text services (no dashboard, so no ingest competes)
(cd $APP && ./run_all.sh start indic english >> $LOG 2>&1)
log "ASR services: GPUs $(gpus)"
for h in "2026-11-14 08" "2026-11-14 09" "2026-11-14 13" "2026-11-14 18" "2026-11-14 19"; do
  [ -f "$O/slots_${h/ /_}.json" ] || stage $PYS clippipe.py fetch "$h"
  stage $PYS clippipe.py asr "$h"
done
(cd $APP && ./run_all.sh stop indic english >> $LOG 2>&1)
for i in $(seq 1 60); do [ -z "$(gpu_apps)" ] && break; sleep 3; done
log "ASR done; GPUs $(gpus)"

# 2. translate: Sarvam, one server per GPU, 16 requests at a time each
(setsid $C/serve.sh 0 11460 $SARVAM 16 32768 -ctk q8_0 -ctv q8_0 > $B/logs/llama_n14_sarvam0.log 2>&1 &)
(setsid $C/serve.sh 1 11461 $SARVAM 16 32768 -ctk q8_0 -ctv q8_0 > $B/logs/llama_n14_sarvam1.log 2>&1 &)
servers_up 11460 11461 || { log "sarvam servers did not come up"; exit 1; }
log "sarvam up; GPUs $(gpus)"
stage $PYS clippipe.py translate 11460,11461
servers_down 11460 11461

# 3. split + tags: 12B on each GPU, 16 at a time, shared 98k context (the 31 Oct card setup)
(setsid $C/serve.sh 0 11462 $G12 16 98304 -ctk q8_0 -ctv q8_0 -ub 256 --kv-unified > $B/logs/llama_n14_12b0.log 2>&1 &)
(setsid $C/serve.sh 1 11463 $G12 16 98304 -ctk q8_0 -ctv q8_0 -ub 256 --kv-unified > $B/logs/llama_n14_12b1.log 2>&1 &)
servers_up 11462 11463 || { log "12B servers did not come up"; exit 1; }
log "12B up; GPUs $(gpus)"
stage $PYS clippipe.py split 11462,11463
stage $PYS clippipe.py assemble
stage $PYS clippipe.py tag 11462,11463
servers_down 11462 11463

# 4. story index (GPU 0)
t=$(date +%s); (CUDA_VISIBLE_DEVICES=0 STORY_DIR=$O/stories STORY_INDEX_DIR=$O/stories/index $PYS story_index.py >> $LOG 2>&1)
echo "{\"stage\": \"index\", \"wall_s\": $(( $(date +%s) - t ))}" >> $O/ticks.jsonl; log "index $(( $(date +%s) - t )) s"
$PYS clippipe.py report >> $LOG 2>&1
log "all stages done"
