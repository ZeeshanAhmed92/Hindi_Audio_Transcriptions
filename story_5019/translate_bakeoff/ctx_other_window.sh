#!/bin/bash
# Context lines for the 2,209 'other' stories on BOTH free GPUs (user 2026-11-21 "do it"). Backup of the live lines + index:
# clips_nov14/stories_backup_2026-11-21_before_other_ctx. Same steps as ctx_window.sh (16 Nov): stop :5014 + all services ->
# Gemma 4 12B on each GPU (np16 98304 --kv-unified -ub 256) -> ctxpipe_other.py run (32 in flight; capped 60 min, resumable)
# -> story_index_ctx.py with ctx + ctx_other into stories/index_ctx_other (news passage vectors copied from index_ctx) ->
# EXIT trap: servers down, services back, :5014 on the UNCHANGED stories/index_ctx (what :5019 shows), test engine :5015 on
# index_ctx_other (if built), slots that failed meanwhile requeued. Launch with setsid.
B=/home/mediaplanet/.cache/translate_bakeoff; C=/home/mediaplanet/.cache/five_min_cards; S=$B/clips_nov14/stories
APP=/home/mediaplanet/Projects/Hindi_Audio_Transcriptions
PYS=/home/mediaplanet/.pyenv/versions/intelli_search/bin/python; PYH=/home/mediaplanet/.pyenv/versions/hindi_transcription/bin/python
G12=$C/models/gemma-4-12b-it-qat-q4_0.gguf
LOG=$B/logs/ctx_other_window.log; export CUDA_DEVICE_ORDER=PCI_BUS_ID PYTHONUTF8=1 HF_HUB_OFFLINE=1
COV="14 Nov 2026 8-10 AM, 1-2 PM, 6-8 PM, 39 channels, 5-min clips: Sarvam English stories split by Gemma 4 12B + 12B context lines"
log(){ echo "$(date '+%F %T') $*" >> $LOG; }
gpu_apps(){ nvidia-smi --query-compute-apps=pid,process_name --format=csv,noheader | grep -vE "soffice|rustdesk" | awk -F, '{print $1}' | paste -sd' '; }
port_pid(){ ss -ltnp | grep ":$1 " | grep -o "pid=[0-9]*" | cut -d= -f2 | head -1; }
servers_up(){ for p in "$@"; do for i in $(seq 1 100); do curl -s -m 3 localhost:$p/health | grep -q ok && break; sleep 3; done; curl -s -m 3 localhost:$p/health | grep -q ok || return 1; done; }
servers_down(){ for p in "$@"; do P=$(port_pid $p); [ -n "$P" ] && kill $P; done; sleep 5; }
engine(){  # port index-dir log
  (cd $B && CUDA_VISIBLE_DEVICES=0 STORY_ENGINE_PORT=$1 STORY_INDEX_DIR=$2 STORY_QCLEAN=1 STORY_WORDNET=1 STORY_RERANKER=mxbai \
     STORY_COVERAGE="$COV" setsid nohup $PYS story_engine.py > $3 2>&1 < /dev/null &)
  for i in $(seq 1 60); do curl -s -m 3 localhost:$1/api/health | grep -q '"ok"' && break; sleep 5; done
  log "story engine $(curl -s -m 3 localhost:$1/api/health | grep -q '"ok"' && echo up || echo 'NOT up') on :$1 with $2"
}
START=$(date '+%F %T'); T0=$(date +%s)
restore(){
  trap - EXIT TERM INT
  for p in $(pgrep -f "ctxpipe_other[.]py run") $(pgrep -f "story_index_ctx[.]py"); do kill $p; done
  servers_down 11462 11463
  (cd $APP && ./run_all.sh start >> $LOG 2>&1)
  log "restored: $(cd $APP && ./run_all.sh status 2>/dev/null | grep -cE ' up ') up"
  engine 5014 $S/index_ctx $B/logs/story_engine.log
  [ -s $S/index_ctx_other/meta.json ] && engine 5015 $S/index_ctx_other $B/logs/story_engine_5015.log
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
P=$(port_pid 5014); [ -n "$P" ] && { kill $P; log "story engine $P stopped"; }
log "stopping all services"; (cd $APP && ./run_all.sh stop >> $LOG 2>&1)
for i in $(seq 1 100); do [ -z "$(gpu_apps)" ] && break; sleep 3; done
[ -n "$(gpu_apps)" ] && { log "GPU still busy after stop: $(gpu_apps) -- abort"; exit 1; }
log "GPUs free: $(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader | paste -sd' ')"

(setsid $C/serve.sh 0 11462 $G12 16 98304 -ctk q8_0 -ctv q8_0 -ub 256 --kv-unified > $B/logs/llama_ctxo_12b0.log 2>&1 &)
(setsid $C/serve.sh 1 11463 $G12 16 98304 -ctk q8_0 -ctv q8_0 -ub 256 --kv-unified > $B/logs/llama_ctxo_12b1.log 2>&1 &)
if servers_up 11462 11463; then
  log "12B up on both GPUs: $(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader | paste -sd' ')"
  t=$(date +%s); (cd $B && timeout 3600 $PYS ctxpipe_other.py run 11462,11463 32 > $B/logs/ctxpipe_other.log 2>&1)
  log "context lines: exit $? in $(( $(date +%s) - t )) s; $(tail -1 $B/logs/ctxpipe_other.log | cut -c1-300)"
else
  log "12B servers did not come up -- see logs/llama_ctxo_12b*.log"
fi
servers_down 11462 11463
if [ -n "$(ls $S/ctx_other/*.json 2>/dev/null)" ]; then
  t=$(date +%s); (cd $B && CUDA_VISIBLE_DEVICES=0 STORY_DIR=$S STORY_INDEX_DIR=$S/index_ctx_other STORY_CTX_DIRS=ctx,ctx_other \
     STORY_REUSE_INDEX=$S/index_ctx $PYS story_index_ctx.py > $B/logs/story_index_ctx_other.log 2>&1)
  log "index_ctx_other: exit $? in $(( $(date +%s) - t )) s; $(grep -v -i warn $B/logs/story_index_ctx_other.log | tail -3 | paste -sd' ' | cut -c1-200)"
fi
log "window work done"
