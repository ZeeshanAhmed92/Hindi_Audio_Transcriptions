#!/bin/bash
# One-round benchmark (user 2026-11-01 14:3x: "first gemma 4b, then 12b; transcription and card time both; transcribe
# separately for each model"). GPU 1 = all ASR (English moved there, Indic 2 at once to fit), GPU 0 = cards + index.
# .env is edited for the run and put back by the EXIT trap, which also restarts all 7 services.
C=/home/mediaplanet/.cache/five_min_cards; APP=/home/mediaplanet/Projects/Hindi_Audio_Transcriptions
PYS=~/.pyenv/versions/intelli_search/bin/python; LOG=$C/logs/bench_window.log; K=1
log(){ echo "$(date '+%F %T') $*" >> $LOG; }
gpulog(){ [ -f $C/logs/gpulog.pid ] && kill $(cat $C/logs/gpulog.pid) 2>/dev/null
          nvidia-smi --query-gpu=timestamp,index,utilization.gpu,memory.used --format=csv,noheader -l 1 > "$1" 2>&1 &
          echo $! > $C/logs/gpulog.pid; }
llama_kill(){ for p in $(ps -eo pid,args | awk '/[l]lama-server -m/ {print $1}'); do kill $p; done; sleep 5; }
health(){ for i in $(seq 1 100); do curl -s -m 2 localhost:$1/health | grep -q '"ok"' && return 0; sleep 3; done; return 1; }
restore(){ llama_kill; [ -f $C/logs/gpulog.pid ] && kill $(cat $C/logs/gpulog.pid) 2>/dev/null
           cp $C/env.before_bench $APP/.env; log ".env restored ($(grep -E '^(ENGLISH_ASR_GPU|INDIC_ASR_CONCURRENCY)=' $APP/.env | paste -sd' '))"
           (cd $APP && ./run_all.sh stop english indic >> $LOG 2>&1; ./run_all.sh start >> $LOG 2>&1)
           log "restored: $(cd $APP && ./run_all.sh status 2>/dev/null | grep -cE ' up ') up"; }
cp $APP/.env $C/env.before_bench
trap restore EXIT
log "stopping all services"; (cd $APP && ./run_all.sh stop >> $LOG 2>&1)
sed -i 's/^ENGLISH_ASR_GPU=0$/ENGLISH_ASR_GPU=1/; s/^INDIC_ASR_CONCURRENCY=3$/INDIC_ASR_CONCURRENCY=2/' $APP/.env
log "bench .env: $(grep -E '^(ENGLISH_ASR_GPU|INDIC_ASR_CONCURRENCY)=' $APP/.env | paste -sd' ')"
(cd $APP && ./run_all.sh start english indic >> $LOG 2>&1)
log "ASR up: $(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader | paste -sd' ')"
for M in e4b g12; do
  if [ $M = e4b ]; then G=$C/models/gemma-4-E4B_q4_0-it.gguf; NP=16; CTX=98304; IDX=""
  else G=$C/models/gemma-4-12b-it-qat-q4_0.gguf; NP=8; CTX=49152; IDX=""; fi
  (setsid $C/serve.sh 0 11441 $G $NP $CTX -ctk q8_0 -ctv q8_0 -ub 256 > $C/logs/bench_$M.log 2>&1 &)
  health 11441 || log "$M health FAILED"
  used=$(nvidia-smi -i 0 --query-gpu=memory.used --format=csv,noheader,nounits); [ $used -gt 9800 ] && IDX="--index-cpu"
  log "$M up on GPU 0 ($used MiB used, $NP slots) index ${IDX:-on GPU 0}"
  gpulog $C/logs/gpu_bench_$M.csv
  (cd $C && CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 $PYS stream_bench.py bench_$M 11441 $NP $K $IDX >> $LOG 2>&1)
  log "$M done: $(awk -F', ' '{if ($4+0>m[$2]) m[$2]=$4+0} END {for (g in m) printf "gpu%s peak %s MiB  ", g, m[g]}' $C/logs/gpu_bench_$M.csv)"
  llama_kill
done
log "bench done"
