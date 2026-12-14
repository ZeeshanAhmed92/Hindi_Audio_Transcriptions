#!/bin/bash
# Context lines on BOTH free GPUs (user 2026-11-16: "first make backup of current stories then go ahead with your recommended
# changes ... calculate the time"). Backup: clips_nov14/stories_backup_2026-11-16_before_context.
# stop the 12B sample server (:11471), the :5014 story engine and all services -> Gemma 4 12B on each GPU (the 14 Nov tags
# setup: np16 98304 --kv-unified -ub 256) -> ctxpipe.py run (32 in flight; capped 150 min, resumable) -> story_index_ctx.py
# (GPU 0) -> EXIT trap: servers down, services back, story engine on stories/index_ctx (old index if the new one is missing;
# rollback = restart with STORY_INDEX_DIR=.../stories/index), slots that failed meanwhile requeued. Launch with setsid.
B=/home/mediaplanet/.cache/translate_bakeoff; C=/home/mediaplanet/.cache/five_min_cards; S=$B/clips_nov14/stories
APP=/home/mediaplanet/Projects/Hindi_Audio_Transcriptions
PYS=/home/mediaplanet/.pyenv/versions/intelli_search/bin/python; PYH=/home/mediaplanet/.pyenv/versions/hindi_transcription/bin/python
G12=$C/models/gemma-4-12b-it-qat-q4_0.gguf
LOG=$B/logs/ctx_window.log; export CUDA_DEVICE_ORDER=PCI_BUS_ID PYTHONUTF8=1 HF_HUB_OFFLINE=1
log(){ echo "$(date '+%F %T') $*" >> $LOG; }
gpu_apps(){ nvidia-smi --query-compute-apps=pid,process_name --format=csv,noheader | grep -vE "soffice|rustdesk" | awk -F, '{print $1}' | paste -sd' '; }
port_pid(){ ss -ltnp | grep ":$1 " | grep -o "pid=[0-9]*" | cut -d= -f2 | head -1; }
servers_up(){ for p in "$@"; do for i in $(seq 1 100); do curl -s -m 3 localhost:$p/health | grep -q ok && break; sleep 3; done; curl -s -m 3 localhost:$p/health | grep -q ok || return 1; done; }
servers_down(){ for p in "$@"; do P=$(port_pid $p); [ -n "$P" ] && kill $P; done; sleep 5; }
START=$(date '+%F %T'); T0=$(date +%s)
restore(){
  trap - EXIT TERM INT
  for p in $(pgrep -f "ctxpipe[.]py run") $(pgrep -f "story_index_ctx[.]py"); do kill $p; done
  servers_down 11462 11463 11471
  (cd $APP && ./run_all.sh start >> $LOG 2>&1)
  log "restored: $(cd $APP && ./run_all.sh status 2>/dev/null | grep -cE ' up ') up"
  IDX=$S/index_ctx; COV="14 Nov 2026 8-10 AM, 1-2 PM, 6-8 PM, 39 channels, 5-min clips: Sarvam English stories split by Gemma 4 12B + 12B context lines"
  if [ ! -s $IDX/meta.json ]; then IDX=$S/index; COV="14 Nov 2026 8-10 AM, 1-2 PM, 6-8 PM, 39 channels, 5-min clips: Sarvam English stories split by Gemma 4 12B"; fi
  (cd $B && CUDA_VISIBLE_DEVICES=0 STORY_INDEX_DIR=$IDX STORY_QCLEAN=1 STORY_WORDNET=1 STORY_RERANKER=mxbai STORY_COVERAGE="$COV" \
     setsid nohup $PYS story_engine.py > $B/logs/story_engine.log 2>&1 < /dev/null &)
  for i in $(seq 1 60); do curl -s -m 3 localhost:5014/api/health | grep -q '"ok"' && break; sleep 5; done
  log "story engine $(curl -s -m 3 localhost:5014/api/health | grep -q '"ok"' && echo up || echo 'NOT up') on :5014 with $IDX"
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

(setsid $C/serve.sh 0 11462 $G12 16 98304 -ctk q8_0 -ctv q8_0 -ub 256 --kv-unified > $B/logs/llama_ctx_12b0.log 2>&1 &)
(setsid $C/serve.sh 1 11463 $G12 16 98304 -ctk q8_0 -ctv q8_0 -ub 256 --kv-unified > $B/logs/llama_ctx_12b1.log 2>&1 &)
if servers_up 11462 11463; then
  log "12B up on both GPUs: $(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader | paste -sd' ')"
  t=$(date +%s); (cd $B && timeout 9000 $PYS ctxpipe.py run 11462,11463 32 > $B/logs/ctxpipe.log 2>&1)
  log "context lines: exit $? in $(( $(date +%s) - t )) s; $(tail -1 $B/logs/ctxpipe.log | cut -c1-300)"
else
  log "12B servers did not come up -- see logs/llama_ctx_12b*.log"
fi
servers_down 11462 11463
t=$(date +%s); (cd $B && CUDA_VISIBLE_DEVICES=0 STORY_DIR=$S STORY_INDEX_DIR=$S/index_ctx $PYS story_index_ctx.py > $B/logs/story_index_ctx.log 2>&1)
log "index_ctx: exit $? in $(( $(date +%s) - t )) s; $(grep -v -i warn $B/logs/story_index_ctx.log | tail -1 | cut -c1-200)"
log "window work done"
