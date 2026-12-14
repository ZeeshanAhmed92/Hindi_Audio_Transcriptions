#!/bin/bash
# Story pipeline on BOTH free GPUs for 31 Oct 20-24 + 1 Nov 17-20, all channels (user 2026-11-14: "free all gpus ... go
# with sarvam translation, and gemma 4 12B plain + second pass for 31 oct and nov 1 data ... make it live on 5019").
# stop card engine + all services -> Sarvam translate (both GPUs) -> 12B split + second pass + tone/category tags (both
# GPUs) -> story index (embeddings) -> EXIT trap: services back, story engine on :5014 (card engine if no index),
# slots that failed meanwhile requeued. Resumable: rerun skips finished slots. Stop early: kill the PID in
# logs/full_run.pid (the trap restores production). Launch with setsid. Log: logs/full_run.log + logs/storypipe.log
B=/home/mediaplanet/.cache/translate_bakeoff; C=/home/mediaplanet/.cache/five_min_cards
APP=/home/mediaplanet/Projects/Hindi_Audio_Transcriptions
PYS=/home/mediaplanet/.pyenv/versions/intelli_search/bin/python; PYH=/home/mediaplanet/.pyenv/versions/hindi_transcription/bin/python
LOG=$B/logs/full_run.log; export CUDA_DEVICE_ORDER=PCI_BUS_ID HF_HUB_OFFLINE=1
SARVAM=$B/models/sarvam-translate.Q8_0.gguf; G12=$C/models/gemma-4-12b-it-qat-q4_0.gguf
echo $$ > $B/logs/full_run.pid
log(){ echo "$(date '+%F %T') $*" >> $LOG; }
gpus(){ nvidia-smi --query-gpu=index,memory.used --format=csv,noheader | paste -sd' '; }
gpu_apps(){ nvidia-smi --query-compute-apps=pid,process_name --format=csv,noheader | grep -vE "soffice|rustdesk" | awk -F, '{print $1}' | paste -sd' '; }
port_pid(){ ss -ltnp | grep ":$1 " | grep -o "pid=[0-9]*" | cut -d= -f2; }
servers_up(){ for p in "$@"; do for i in $(seq 1 100); do curl -s -m 3 localhost:$p/health | grep -q ok && break; sleep 3; done; curl -s -m 3 localhost:$p/health | grep -q ok || return 1; done; }
servers_down(){ for p in "$@"; do P=$(port_pid $p); [ -n "$P" ] && kill $P; done; sleep 5; }
START=$(date '+%F %T'); T0=$(date +%s)
restore(){
  trap - EXIT TERM INT
  for p in $(pgrep -f "^$PYS storypipe.py"); do kill $p; done
  servers_down 11460 11461 11462 11463
  (cd $APP && ./run_all.sh start >> $LOG 2>&1)
  log "restored: $(cd $APP && ./run_all.sh status 2>/dev/null | grep -cE ' up ') up"
  if [ -s $B/stories/index/meta.json ]; then
    (cd $B && CUDA_VISIBLE_DEVICES=0 setsid nohup $PYS story_engine.py > $B/logs/story_engine.log 2>&1 < /dev/null &)
    for i in $(seq 1 60); do curl -s -m 3 localhost:5014/api/health | grep -q '"ok"' && break; sleep 5; done
    log "story engine $(curl -s -m 3 localhost:5014/api/health | grep -q '"ok"' && echo up || echo 'NOT up') on :5014"
  else
    $C/engine_up_v13b.sh; log "no story index yet: card engine back on :5014"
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

log "start; GPU apps: $(gpu_apps)"
for p in $(pgrep -f "^$PYS card_engine.py") $(pgrep -f "^$PYS story_engine.py"); do kill $p; log "engine $p stopped"; done
log "stopping all services"; (cd $APP && ./run_all.sh stop >> $LOG 2>&1)
for i in $(seq 1 100); do [ -z "$(gpu_apps)" ] && break; sleep 3; done
[ -n "$(gpu_apps)" ] && { log "GPU still busy after stop: $(gpu_apps) -- abort"; exit 1; }
log "GPUs free: $(gpus)"

# 1. translate: Sarvam, one server per GPU, 16 requests at a time each
(setsid $C/serve.sh 0 11460 $SARVAM 16 32768 -ctk q8_0 -ctv q8_0 > $B/logs/llama_run_sarvam0.log 2>&1 &)
(setsid $C/serve.sh 1 11461 $SARVAM 16 32768 -ctk q8_0 -ctv q8_0 > $B/logs/llama_run_sarvam1.log 2>&1 &)
servers_up 11460 11461 || { log "sarvam servers did not come up"; exit 1; }
log "sarvam up; GPUs $(gpus)"; t=$(date +%s)
(cd $B && $PYS storypipe.py translate 11460,11461 32 >> $LOG 2>&1)
log "TRANSLATE stage $(( $(date +%s) - t )) s"; servers_down 11460 11461

# 2. split + second pass + tags: 12B fully on each GPU, 4 requests at a time each
(setsid $C/serve.sh 0 11462 $G12 4 24576 -ctk q8_0 -ctv q8_0 > $B/logs/llama_run_12b0.log 2>&1 &)
(setsid $C/serve.sh 1 11463 $G12 4 24576 -ctk q8_0 -ctv q8_0 > $B/logs/llama_run_12b1.log 2>&1 &)
servers_up 11462 11463 || { log "12B servers did not come up"; exit 1; }
log "12B up; GPUs $(gpus)"; t=$(date +%s)
(cd $B && $PYS storypipe.py split 11462,11463 8 >> $LOG 2>&1)
log "SPLIT stage $(( $(date +%s) - t )) s"; t=$(date +%s)
(cd $B && $PYS storypipe.py tag 11462,11463 8 >> $LOG 2>&1)
log "TAG stage $(( $(date +%s) - t )) s"; servers_down 11462 11463

# 3. story index (embeddings of story passages, GPU 0)
if [ -f $B/story_index.py ]; then
  t=$(date +%s); (cd $B && CUDA_VISIBLE_DEVICES=0 $PYS story_index.py >> $LOG 2>&1); log "INDEX stage $(( $(date +%s) - t )) s"
fi
log "all stages done"
