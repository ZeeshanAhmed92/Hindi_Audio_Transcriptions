#!/bin/bash
# GPU window 2026-11-01 (user: "utilize both gpus for cards ... 12B and 26B ... ETAs"): after the full-hour 5-min ASR run
# -> 12B cards (one copy per GPU) for all 1,104 windows -> index + search on GPU -> 26B cards (layer split over both
# GPUs) until CUT26 -> index + search -> restore all 7 services. EXIT trap always restores.
C=/home/mediaplanet/.cache/five_min_cards; S=$C/sentq; APP=/home/mediaplanet/Projects/Hindi_Audio_Transcriptions
PY=~/.pyenv/versions/hindi_transcription/bin/python; PYS=~/.pyenv/versions/intelli_search/bin/python
LOG=$C/logs/full_window.log; ASR_PID=$1; CUT26=$(date -d "05:05" +%s)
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

# ---- Gemma 4 12B: one copy per GPU, 16 slots each
gpulog $C/logs/gpu_g12_full.csv; t=$(date +%s)
(setsid $C/serve.sh 0 11441 $C/models/gemma-4-12b-it-qat-q4_0.gguf 16 98304 -ctk q8_0 -ctv q8_0 -ub 256 > $C/logs/g12_full_gpu0.log 2>&1 &)
(setsid $C/serve.sh 1 11442 $C/models/gemma-4-12b-it-qat-q4_0.gguf 16 98304 -ctk q8_0 -ctv q8_0 -ub 256 > $C/logs/g12_full_gpu1.log 2>&1 &)
health 11441 11442 || log "12B health FAILED"; log "12B loaded in $(( $(date +%s) - t )) s"
$PY $C/cards5.py run $C/windows_2026-10-31_21.json g12_full 11441,11442 32 120 --v3 >> $LOG 2>&1
log "12B cards done"; llama_kill
gpulog $C/logs/gpu_index_g12.csv
(cd $S && $PYS cardsearch.py index g12_full --device cuda --prefix _g12 >> $LOG 2>&1); log "12B index done"
(cd $S && $PYS cardsearch.py search queries.json card_out.json --device cuda --prefix _g12 >> $LOG 2>&1); log "12B search done"

# ---- Gemma 4 26B-A4B: one copy over both GPUs (layer split), 24 slots
gpulog $C/logs/gpu_g26_full.csv; t=$(date +%s)
(setsid $C/serve.sh 0,1 11443 $C/models/gemma-4-26B_q4_0-it.gguf 24 147456 -sm layer -ctk q8_0 -ctv q8_0 -ub 256 > $C/logs/g26_full.log 2>&1 &)
health 11443 || log "26B health FAILED"; log "26B loaded in $(( $(date +%s) - t )) s"
mins=$(( (CUT26 - $(date +%s)) / 60 )); log "26B submits for $mins min"
[ $mins -gt 5 ] && $PY $C/cards5.py run $C/windows_2026-10-31_21.json g26_full 11443 24 $mins --v3 >> $LOG 2>&1
log "26B cards done"; llama_kill
gpulog $C/logs/gpu_index_g26.csv
(cd $S && $PYS cardsearch.py index g26_full --device cuda --prefix _g26 >> $LOG 2>&1); log "26B index done"
(cd $S && $PYS cardsearch.py search queries.json card_out_g26.json --device cuda --prefix _g26 >> $LOG 2>&1); log "26B search done"
log "window done"
