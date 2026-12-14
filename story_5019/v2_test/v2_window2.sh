#!/bin/bash
# PLAN5 second GPU window: the Qwen part only (window 1 on 2026-11-24 01:10-06:14 built ingest/ + index/, then vLLM failed
# to start: transformers 5.24 too new for vLLM 0.8.5 -> pinned 4.51.3). Stop :5014 + all services -> vLLM Qwen2.5-7B-AWQ
# on GPU 0 (guidance JSON backend: one backend for all requests) -> smoke_llm.py (abort + restore if it fails) ->
# engine_v2 :5074 (query embeddings on GPU 1) + v2 page :5079 -> run5.py -> EXIT trap: v2 servers down, services back,
# :5014 back on the LIVE settings via start_story_engine.sh, slots that failed meanwhile requeued. Launch with setsid.
V=/home/mediaplanet/.cache/v2_test; B=/home/mediaplanet/.cache/translate_bakeoff
APP=/home/mediaplanet/Projects/Hindi_Audio_Transcriptions
PYS=/home/mediaplanet/.pyenv/versions/intelli_search/bin/python; PYH=/home/mediaplanet/.pyenv/versions/hindi_transcription/bin/python
VP=/home/mediaplanet/venvs/vllm/bin/python
QWEN=$(ls -d /home/mediaplanet/.cache/huggingface/hub/models--Qwen--Qwen2.5-7B-Instruct-AWQ/snapshots/*/ | head -1)
LOG=$V/logs/v2_window.log; export CUDA_DEVICE_ORDER=PCI_BUS_ID PYTHONUTF8=1 HF_HUB_OFFLINE=1
log(){ echo "$(date '+%F %T') [w2] $*" >> $LOG; }
gpu_apps(){ nvidia-smi --query-compute-apps=pid,process_name --format=csv,noheader | grep -vE "soffice|rustdesk" | awk -F, '{print $1}' | paste -sd' '; }
port_pid(){ ss -ltnp | grep ":$1 " | grep -o "pid=[0-9]*" | cut -d= -f2 | head -1; }
servers_down(){ for p in "$@"; do P=$(port_pid $p); [ -n "$P" ] && kill $P; done; sleep 8; }
START=$(date '+%F %T'); T0=$(date +%s)
restore(){
  trap - EXIT TERM INT
  for p in $(pgrep -f "run5[.]py") $(pgrep -f "smoke_llm[.]py"); do kill $p; done
  servers_down 8000 5074 5079
  pkill -f "vllm.entrypoints" ; sleep 5
  (cd $APP && ./run_all.sh start >> $LOG 2>&1)
  log "restored: $(cd $APP && ./run_all.sh status 2>/dev/null | grep -cE ' up ') up"
  (cd $B && ./start_story_engine.sh >> $LOG 2>&1)
  log "live :5014 health: $(curl -s -m 5 localhost:5014/api/health | grep -o '"reranker":"[a-z_]*"')"
  sleep 60
  IDS=$(cd $APP && $PYH -c "import db, json; print(json.dumps([r['id'] for r in db.query(\"SELECT id FROM slots WHERE status='error' AND updated_at >= '$START'\")]))")
  if [ "$IDS" != "[]" ]; then log "requeue $IDS: $(curl -s -m 60 -X POST localhost:5003/api/dash/jobs/requeue-failed -H 'Content-Type: application/json' -d "{\"slot_ids\": $IDS}" | cut -c1-120)"
  else log "no slot failed during the stop"; fi
  log "GPUs after restore: $(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader | paste -sd' '); window $(( ($(date +%s) - T0) / 60 )) min"
}
[ -n "$QWEN" ] && [ -s $V/index/vecs_windows.npz ] && [ -s $V/index/fts.sqlite ] || { log "missing model / index -- nothing stopped"; exit 1; }
trap restore EXIT TERM INT
log "start; GPU apps: $(gpu_apps)"
P=$(port_pid 5014); [ -n "$P" ] && { kill $P; log "story engine $P stopped"; }
log "stopping all services"; (cd $APP && ./run_all.sh stop >> $LOG 2>&1)
for i in $(seq 1 100); do [ -z "$(gpu_apps)" ] && break; sleep 3; done
[ -n "$(gpu_apps)" ] && { log "GPU still busy after stop: $(gpu_apps) -- abort"; exit 1; }
log "GPUs free: $(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader | paste -sd' ')"
(CUDA_VISIBLE_DEVICES=0 setsid $VP -m vllm.entrypoints.openai.api_server --model $QWEN \
   --served-model-name Qwen/Qwen2.5-7B-Instruct-AWQ --quantization awq_marlin --gpu-memory-utilization 0.88 --max-model-len 8192 \
   --max-num-seqs 32 --enable-prefix-caching --guided-decoding-backend guidance --host 127.0.0.1 --port 8000 > $V/logs/vllm.log 2>&1 &)
for i in $(seq 1 120); do curl -s -m 3 localhost:8000/v1/models | grep -q Qwen && break; pgrep -f "vllm.entrypoints" > /dev/null || break; sleep 5; done
curl -s -m 3 localhost:8000/v1/models | grep -q Qwen || { log "vLLM not up -- abort: $(grep -E 'Error|error' $V/logs/vllm.log | tail -1 | cut -c1-200)"; exit 1; }
log "vLLM Qwen up in $(( ($(date +%s) - T0) / 60 )) min; GPUs $(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader | paste -sd' ')"
(cd $V && $PYS smoke_llm.py >> $V/logs/smoke_llm.log 2>&1) || { log "LLM smoke test FAILED -- abort: $(tail -1 $V/logs/smoke_llm.log | cut -c1-200)"; exit 1; }
log "LLM smoke OK: $(grep -o 'judge OK [0-9.]*s' $V/logs/smoke_llm.log | tail -1)"
(cd $V && CUDA_VISIBLE_DEVICES=1 V2_EMBED_DEVICE=cuda V2_PLANNER=1 V2_WINDOWS=1 V2_CARDS=1 V2_FTS=1 V2_JUDGE=1 V2_TWOHOP=1 \
   V2_JUDGE_CAP=300 V2_INFLIGHT=12 V2_LLM_TIMEOUT=300 setsid nohup $PYS engine_v2.py > $V/logs/engine_v2.log 2>&1 < /dev/null &)
(cd $V/ui && TEST_UI_PORT=5079 TEST_ENGINE_PORT=5074 setsid nohup $PYS server.py > $V/logs/ui_5079.log 2>&1 < /dev/null &)
for i in $(seq 1 60); do curl -s -m 3 localhost:5074/api/health | grep -q '"ok"' && break; sleep 5; done
curl -s -m 3 localhost:5074/api/health | grep -q '"ok"' || { log "engine_v2 not up -- abort: $(tail -1 $V/logs/engine_v2.log | cut -c1-200)"; exit 1; }
log "engine_v2 up: $(curl -s -m 3 localhost:5074/api/health | cut -c1-200)"
t=$(date +%s); (cd $V && timeout 9000 $PYS run5.py results5.json >> $V/logs/run5.log 2>&1)
log "run5 done in $(( ($(date +%s) - t) / 60 )) min: $(tail -1 $V/logs/run5.log)"
[ -f $V/HOLD ] && { log "HOLD file present: v2 servers stay up, production waits (rm $V/HOLD to restore)"; while [ -f $V/HOLD ]; do sleep 30; done; }
log "window end"
