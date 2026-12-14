#!/bin/bash
# GPU window 2026-11-01, part 3 (user: cards must start as each 5-min transcript arrives -> real ETA): after the full-hour
# 5-min ASR run, replay its arrival times in real time against Gemma 12B (one copy per GPU) then Gemma 26B (both GPUs),
# indexing each card on arrival; then restore all 7 services. EXIT trap always restores.
C=/home/mediaplanet/.cache/five_min_cards; S=$C/sentq; APP=/home/mediaplanet/Projects/Hindi_Audio_Transcriptions
PYS=~/.pyenv/versions/intelli_search/bin/python; LOG=$C/logs/window3.log; ASR_PID=$1
log(){ echo "$(date '+%F %T') $*" >> $LOG; }
gpulog(){ [ -f $C/logs/gpulog.pid ] && kill $(cat $C/logs/gpulog.pid) 2>/dev/null
          nvidia-smi --query-gpu=timestamp,index,utilization.gpu,memory.used --format=csv,noheader -l 2 > "$1" 2>&1 &
          echo $! > $C/logs/gpulog.pid; }
llama_kill(){ for p in $(ps -eo pid,args | awk '/[l]lama-server -m/ {print $1}'); do kill $p; done; sleep 5; }
health(){ for i in $(seq 1 100); do ok=0; for p in "$@"; do curl -s -m 2 localhost:$p/health | grep -q '"ok"' && ok=$((ok+1)); done
          [ $ok = $# ] && return 0; sleep 3; done; return 1; }
restore(){ llama_kill; [ -f $C/logs/gpulog.pid ] && kill $(cat $C/logs/gpulog.pid) 2>/dev/null
           (cd $APP && ./run_all.sh start >> $LOG 2>&1); log "restored: $(cd $APP && ./run_all.sh status 2>/dev/null | grep -cE ' up ') up"; }
trap restore EXIT
log "waiting for ASR run pid $ASR_PID"
while kill -0 $ASR_PID 2>/dev/null; do sleep 10; done
log "ASR done"; (cd $APP && ./run_all.sh stop english indic >> $LOG 2>&1)
# ---- Gemma 4 12B, one copy per GPU (16 slots each)
(setsid $C/serve.sh 0 11441 $C/models/gemma-4-12b-it-qat-q4_0.gguf 16 98304 -ctk q8_0 -ctv q8_0 -ub 256 > $C/logs/g12p_gpu0.log 2>&1 &)
(setsid $C/serve.sh 1 11442 $C/models/gemma-4-12b-it-qat-q4_0.gguf 16 98304 -ctk q8_0 -ctv q8_0 -ub 256 > $C/logs/g12p_gpu1.log 2>&1 &)
health 11441 11442 || log "12B health FAILED"; log "12B up"; gpulog $C/logs/gpu_g12p.csv
(cd $C && $PYS pipeline.py g12p 11441,11442 32 --threads 10 --stop-at 05:00 >> $LOG 2>&1); log "12B replay done"
llama_kill; gpulog $C/logs/gpu_search_g12p.csv
(cd $S && $PYS cardsearch.py search queries.json card_out.json --device cuda --prefix _g12p >> $LOG 2>&1); log "12B search done"
# ---- Gemma 4 26B-A4B, one copy over both GPUs (layer split, 24 slots)
(setsid $C/serve.sh 0,1 11443 $C/models/gemma-4-26B_q4_0-it.gguf 24 147456 -sm layer -ctk q8_0 -ctv q8_0 -ub 256 > $C/logs/g26p.log 2>&1 &)
health 11443 || log "26B health FAILED"; log "26B up"; gpulog $C/logs/gpu_g26p.csv
(cd $C && $PYS pipeline.py g26p 11443 24 --threads 10 --stop-at 05:40 >> $LOG 2>&1); log "26B replay done"
log "window done"
