#!/bin/bash
# English embedding benchmark on BOTH GPUs (user 2026-11-05 23:10: "first complete the benchmark, utilize full gpus"):
# stop the single-GPU run, the card engine and all 7 services -> encode (2 models per GPU, in parallel) -> score (half
# the questions per GPU) -> report -> EXIT trap: services back, card engine back, slots that failed meanwhile requeued.
C=/home/mediaplanet/.cache/five_min_cards; APP=/home/mediaplanet/Projects/Hindi_Audio_Transcriptions
PYS=/home/mediaplanet/.pyenv/versions/intelli_search/bin/python; PYH=/home/mediaplanet/.pyenv/versions/hindi_transcription/bin/python
LOG=$C/logs/bench_full.log; export CUDA_DEVICE_ORDER=PCI_BUS_ID
log(){ echo "$(date '+%F %T') $*" >> $LOG; }
gpu_apps(){ nvidia-smi --query-compute-apps=pid,process_name --format=csv,noheader | grep -vE "soffice|rustdesk" | awk -F, '{print $1}' | paste -sd' '; }
START=$(date '+%F %T')
restore(){
  (cd $APP && ./run_all.sh start >> $LOG 2>&1)
  log "restored: $(cd $APP && ./run_all.sh status 2>/dev/null | grep -cE ' up ') up"
  $C/engine_up_v13b.sh
  for i in $(seq 1 60); do curl -s -m 3 localhost:5014/api/health | grep -q '"ok"' && break; sleep 5; done
  log "card engine $(curl -s -m 3 localhost:5014/api/health | grep -q '"ok"' && echo up || echo 'NOT up')"
  sleep 60
  IDS=$(cd $APP && $PYH -c "import db, json; print(json.dumps([r['id'] for r in db.query(\"SELECT id FROM slots WHERE status='error' AND updated_at >= '$START'\")]))")
  if [ "$IDS" != "[]" ]; then
    log "requeue $IDS: $(curl -s -m 60 -X POST localhost:5003/api/dash/jobs/requeue-failed -H 'Content-Type: application/json' -d "{\"slot_ids\": $IDS}" | cut -c1-120)"
  else
    log "no slot failed during the stop"
  fi
  log "GPUs after restore: $(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader | paste -sd' ')"
}
trap restore EXIT

log "start; GPU apps: $(gpu_apps)"
for p in $(pgrep -f "^$PYS embed_bench.py"); do kill $p; log "single-GPU benchmark $p stopped"; done
for p in $(pgrep -f "^$PYS card_engine.py"); do kill $p; log "card engine $p stopped"; done
log "stopping all services"; (cd $APP && ./run_all.sh stop >> $LOG 2>&1)
for i in $(seq 1 100); do [ -z "$(gpu_apps)" ] && break; sleep 3; done
[ -n "$(gpu_apps)" ] && { log "GPU still busy after stop: $(gpu_apps) -- abort"; exit 1; }
log "GPUs free: $(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader | paste -sd' ')"

t=$(date +%s)
(cd $C && CUDA_VISIBLE_DEVICES=0 $PYS embed_bench.py encode qwen3-0.6b,nomic-v1.5 >> $C/logs/bench_full_gpu0.log 2>&1) &
(cd $C && CUDA_VISIBLE_DEVICES=1 $PYS embed_bench.py encode mxbai-large,bge-large-en >> $C/logs/bench_full_gpu1.log 2>&1) &
wait
log "encode done in $(( $(date +%s) - t )) s: $(ls $C/embbench/*.npy 2>/dev/null | xargs -n1 basename | paste -sd' ')"
[ $(ls $C/embbench/*.npy 2>/dev/null | wc -l) -ge 4 ] || { log "encode incomplete -- abort"; exit 1; }
t=$(date +%s)
(cd $C && CUDA_VISIBLE_DEVICES=0 $PYS embed_bench.py score 0 2 >> $C/logs/bench_full_gpu0.log 2>&1) &
(cd $C && CUDA_VISIBLE_DEVICES=1 $PYS embed_bench.py score 1 2 >> $C/logs/bench_full_gpu1.log 2>&1) &
wait
log "score done in $(( $(date +%s) - t )) s"
(cd $C && $PYS embed_bench.py report >> $LOG 2>&1)
log "report written: $C/embed_bench.json"
