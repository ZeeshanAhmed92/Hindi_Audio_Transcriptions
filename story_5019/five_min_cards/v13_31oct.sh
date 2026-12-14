#!/bin/bash
# v13 cards for 31 Oct 20-24 (user 2026-11-03 01:25: "then make cards for 31 oct files first, apply retry as well"):
# stop the warm job + all 7 services -> Gemma 4 E4B on both GPUs (16 slots each) -> cards_v13.py (passes 1-3 = retries)
# on the 4,098 31 Oct windows not yet carded (v13_276 already holds the other 276) -> index v13_31oct + v13_276 on GPU
# (prefix _v13) -> EXIT trap: restore all 7 services, the warm job (if before 07:00) and the test card engine on v13.
C=/home/mediaplanet/.cache/five_min_cards; S=$C/sentq; APP=/home/mediaplanet/Projects/Hindi_Audio_Transcriptions
PY=/home/mediaplanet/.pyenv/versions/hindi_transcription/bin/python; PYS=/home/mediaplanet/.pyenv/versions/intelli_search/bin/python
LOG=$C/logs/v13_31oct.log; export CUDA_DEVICE_ORDER=PCI_BUS_ID
log(){ echo "$(date '+%F %T') $*" >> $LOG; }
health(){ for i in $(seq 1 100); do curl -s -m 2 localhost:$1/health | grep -q '"ok"' && return 0; sleep 3; done; return 1; }
llama_kill(){ for p in $(ps -eo pid,args | awk '/[l]lama-server -m/ {print $1}'); do kill $p; done; sleep 5; }
# Not ours and small, never stopped: LibreOffice (100 MiB since 10-17) and RustDesk (140 MiB, the remote-desktop session).
gpu_apps(){ nvidia-smi --query-compute-apps=pid,process_name --format=csv,noheader | grep -vE "soffice|rustdesk" | awk -F, '{print $1}' | paste -sd' '; }
engine_up(){ (cd $S && PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CUDA_VISIBLE_DEVICES=0 "$@" \
              setsid nohup $PYS card_engine.py > $C/logs/card_engine.log 2>&1 < /dev/null &) ; }
restore(){
  llama_kill
  (cd $APP && ./run_all.sh start >> $LOG 2>&1)
  log "restored: $(cd $APP && ./run_all.sh status 2>/dev/null | grep -cE ' up ') up"
  [ $(date +%H) -lt 7 ] && { (cd $APP && setsid nohup scripts/warm_full_form_plans.sh --until 07:00 --workers 2 >> $APP/Logs/full_form_plans.log 2>&1 < /dev/null &); log "warm job restarted (until 07:00)"; }
  if [ -f $S/items_v13.json ] && [ -f $S/item_vecs_v13.npz ]; then
    engine_up env CARD_PREFIX=_v13 CARD_WINDOWS=$C/windows_chunks_4h.json "CARD_COVERAGE=31 Oct 2026, 8 PM to midnight (v13 cards)"
    log "card engine started on the v13 cards"
  else
    engine_up env; log "card engine started on the OLD 4-hour cards (no v13 index)"
  fi
}
trap restore EXIT

log "start; GPU apps: $(gpu_apps)"
for p in $(ps -eo pid,args | awk '/[c]ard_engine.py/ && /python/ {print $1}'); do kill $p; log "card engine $p stopped"; done
for p in $(ps -eo pid,args | awk '/[w]arm_full_form_plans.py/ && /python/ {print $1}'); do kill -TERM $p; log "warm job $p stopped (SIGTERM; plans stay valid 3 days)"; done
log "stopping all services"; (cd $APP && ./run_all.sh stop >> $LOG 2>&1)
# First try (01:14) aborted after 90 s on pid 777877 (140 MiB, gone a minute later: a worker still exiting). Wait up to
# 5 min, name what is left, stop leftovers of our own services by PID, abort only if the GPU is still not free.
for i in $(seq 1 100); do [ -z "$(gpu_apps)" ] && break; sleep 3; done
if [ -n "$(gpu_apps)" ]; then
  for p in $(gpu_apps); do log "GPU still used by $p: $(ps -o args= -p $p | cut -c1-200)"; done
  for p in $(gpu_apps); do
    ps -o args= -p $p | grep -qE "Hindi_Audio_Transcriptions|indic_asr|english_asr|translit|translate|related|hsearch|app.py" \
      && { kill $p; log "stopped leftover $p"; }
  done
  sleep 20
  [ -n "$(gpu_apps)" ] && { log "GPU still busy after stop: $(gpu_apps) -- abort"; exit 1; }
fi
log "GPUs free: $(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader | paste -sd' ')"

startE4B(){ (setsid $C/serve.sh 0 11441 $C/models/gemma-4-E4B_q4_0-it.gguf 16 98304 -ctk q8_0 -ctv q8_0 -ub 256 --kv-unified > $C/logs/v13_gpu0.log 2>&1 &)
            (setsid $C/serve.sh 1 11442 $C/models/gemma-4-E4B_q4_0-it.gguf 16 98304 -ctk q8_0 -ctv q8_0 -ub 256 --kv-unified > $C/logs/v13_gpu1.log 2>&1 &)
            health 11441 && health 11442; }
startE4B || { log "E4B not healthy on both GPUs - retry"; llama_kill; startE4B || { log "E4B FAILED twice - abort"; exit 1; }; }
log "E4B up on both GPUs: $(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader | paste -sd' ')"

t=$(date +%s)
(cd $C && $PY cards_v13.py windows_chunks_4h.json v13_31oct 11441,11442 32 --ids $C/v13_31oct_todo.txt >> $LOG 2>&1)
log "cards done in $(( $(date +%s) - t )) s"
llama_kill
t=$(date +%s)
(cd $S && $PYS cardsearch.py index v13_31oct,v13_276 --device cuda --prefix _v13 --windows $C/windows_chunks_4h.json >> $LOG 2>&1)
log "index done in $(( $(date +%s) - t )) s"
log "overnight done"
