#!/bin/bash
# PLAN5 GPU window (user 2026-11-24: "Stop production for it"). Stop :5014 + all services -> Gemma 4 12B on both GPUs:
# v2_ingest teaser, resplit, ctx, assemble -> v2_index (vectors on GPU 0) -> vLLM Qwen2.5-7B-AWQ on GPU 0 + engine_v2 :5074
# (query embeddings on GPU 1) + v2 page :5079 -> run5.py (PLAN5 questions) -> EXIT trap: v2 servers down, services back,
# :5014 back on the LIVE settings via start_story_engine.sh (NOT the old window engine(), which restores the base
# reranker), slots that failed meanwhile requeued. Launch with setsid.
V=/home/mediaplanet/.cache/v2_test; B=/home/mediaplanet/.cache/translate_bakeoff; C=/home/mediaplanet/.cache/five_min_cards
APP=/home/mediaplanet/Projects/Hindi_Audio_Transcriptions
PYS=/home/mediaplanet/.pyenv/versions/intelli_search/bin/python; PYH=/home/mediaplanet/.pyenv/versions/hindi_transcription/bin/python
G12=$C/models/gemma-4-12b-it-qat-q4_0.gguf; QWEN=$(ls -d /home/mediaplanet/.cache/huggingface/hub/models--Qwen--Qwen2.5-7B-Instruct-AWQ/snapshots/*/ | head -1)
LOG=$V/logs/v2_window.log; export CUDA_DEVICE_ORDER=PCI_BUS_ID PYTHONUTF8=1 HF_HUB_OFFLINE=1
log(){ echo "$(date '+%F %T') $*" >> $LOG; }
gpu_apps(){ nvidia-smi --query-compute-apps=pid,process_name --format=csv,noheader | grep -vE "soffice|rustdesk" | awk -F, '{print $1}' | paste -sd' '; }
port_pid(){ ss -ltnp | grep ":$1 " | grep -o "pid=[0-9]*" | cut -d= -f2 | head -1; }
servers_up(){ for p in "$@"; do for i in $(seq 1 120); do curl -s -m 3 localhost:$p/health | grep -q ok && break; sleep 3; done; curl -s -m 3 localhost:$p/health | grep -q ok || return 1; done; }
servers_down(){ for p in "$@"; do P=$(port_pid $p); [ -n "$P" ] && kill $P; done; sleep 8; }
START=$(date '+%F %T'); T0=$(date +%s)
restore(){
  trap - EXIT TERM INT
  for p in $(pgrep -f "v2_ingest[.]py") $(pgrep -f "v2_index[.]py") $(pgrep -f "run5[.]py"); do kill $p; done
  servers_down 11462 11463 8000 5074 5079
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
[ -s $G12 ] && [ -n "$QWEN" ] && [ -x /home/mediaplanet/venvs/vllm/bin/python ] || { log "missing model / vllm -- nothing stopped"; exit 1; }
trap restore EXIT TERM INT
log "start; GPU apps: $(gpu_apps)"
P=$(port_pid 5014); [ -n "$P" ] && { kill $P; log "story engine $P stopped"; }
log "stopping all services"; (cd $APP && ./run_all.sh stop >> $LOG 2>&1)
for i in $(seq 1 100); do [ -z "$(gpu_apps)" ] && break; sleep 3; done
[ -n "$(gpu_apps)" ] && { log "GPU still busy after stop: $(gpu_apps) -- abort"; exit 1; }
log "GPUs free: $(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader | paste -sd' ')"
(setsid $C/serve.sh 0 11462 $G12 16 98304 -ctk q8_0 -ctv q8_0 -ub 256 --kv-unified > $V/logs/llama_12b0.log 2>&1 &)
(setsid $C/serve.sh 1 11463 $G12 16 98304 -ctk q8_0 -ctv q8_0 -ub 256 --kv-unified > $V/logs/llama_12b1.log 2>&1 &)
servers_up 11462 11463 || { log "12B servers not up -- abort"; exit 1; }
log "12B up on both GPUs"
for st in teaser resplit ctx assemble; do
  t=$(date +%s); (cd $V && $PYS v2_ingest.py $st 11462,11463 32 >> $V/logs/v2_ingest_$st.log 2>&1) || { log "ingest $st FAILED -- abort"; exit 1; }
  log "ingest $st done in $(( ($(date +%s) - t) / 60 )) min"
done
servers_down 11462 11463
t=$(date +%s); (cd $V && CUDA_VISIBLE_DEVICES=0 $PYS v2_index.py >> $V/logs/v2_index.log 2>&1) || { log "index FAILED -- abort"; exit 1; }
log "index done in $(( ($(date +%s) - t) / 60 )) min: $(tail -1 $V/logs/v2_index.log)"
(CUDA_VISIBLE_DEVICES=0 setsid /home/mediaplanet/venvs/vllm/bin/python -m vllm.entrypoints.openai.api_server --model $QWEN \
   --served-model-name Qwen/Qwen2.5-7B-Instruct-AWQ --quantization awq_marlin --gpu-memory-utilization 0.88 --max-model-len 8192 \
   --max-num-seqs 32 --enable-prefix-caching --host 127.0.0.1 --port 8000 > $V/logs/vllm.log 2>&1 &)
for i in $(seq 1 120); do curl -s -m 3 localhost:8000/v1/models | grep -q Qwen && break; sleep 5; done
curl -s -m 3 localhost:8000/v1/models | grep -q Qwen || { log "vLLM not up -- abort"; exit 1; }
log "vLLM Qwen up; GPUs $(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader | paste -sd' ')"
(cd $V && CUDA_VISIBLE_DEVICES=1 V2_EMBED_DEVICE=cuda V2_PLANNER=1 V2_WINDOWS=1 V2_CARDS=1 V2_FTS=1 V2_JUDGE=1 V2_TWOHOP=1 \
   V2_JUDGE_CAP=300 V2_INFLIGHT=12 V2_LLM_TIMEOUT=300 setsid nohup $PYS engine_v2.py > $V/logs/engine_v2.log 2>&1 < /dev/null &)
(cd $V/ui && TEST_UI_PORT=5079 TEST_ENGINE_PORT=5074 setsid nohup $PYS server.py > $V/logs/ui_5079.log 2>&1 < /dev/null &)
for i in $(seq 1 60); do curl -s -m 3 localhost:5074/api/health | grep -q '"ok"' && break; sleep 5; done
curl -s -m 3 localhost:5074/api/health | grep -q '"ok"' || { log "engine_v2 not up -- abort"; exit 1; }
log "engine_v2 up: $(curl -s -m 3 localhost:5074/api/health | cut -c1-200)"
t=$(date +%s); (cd $V && timeout 9000 $PYS run5.py results5.json >> $V/logs/run5.log 2>&1)
log "run5 done in $(( ($(date +%s) - t) / 60 )) min: $(tail -1 $V/logs/run5.log)"
[ -f $V/HOLD ] && { log "HOLD file present: v2 servers stay up, production waits (rm $V/HOLD to restore)"; while [ -f $V/HOLD ]; do sleep 30; done; }
log "window end"
