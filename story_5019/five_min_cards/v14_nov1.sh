#!/bin/bash
# v14 test + 1 Nov cards in ONE production stop (user 2026-11-03 06:00: "yes i want nov 1 cards as well ... if ads are
# label properly then in my search i dont want ads transcribed data, i only want news data"):
#   stop warm job + card engine + all 7 services -> E4B 2x16 slots
#   -> v14 on the 40 tuning chunks + 145 31 Oct ad test windows -> score_tune40 (v13 vs v14) -> v14_check.py (rule fixed
#      in its docstring) -> winner
#   -> v14 won: v14 on 1 Nov (3,277) + the other 591 31 Oct windows with an ad item;  v13 won: v13 on 1 Nov only
#   -> restore production + :5014 on the 31 Oct v13 index meanwhile -> index on GPU 1 beside indic ASR (offline Hub,
#      unchanged entries reuse _v13 vectors) -> :5014 on 31 Oct + 1 Nov (v14: ad time left out of the transcript net)
# EXIT trap restores production if anything aborts.
C=/home/mediaplanet/.cache/five_min_cards; S=$C/sentq; APP=/home/mediaplanet/Projects/Hindi_Audio_Transcriptions
PY=/home/mediaplanet/.pyenv/versions/hindi_transcription/bin/python; PYS=/home/mediaplanet/.pyenv/versions/intelli_search/bin/python
LOG=$C/logs/v14_nov1.log; export CUDA_DEVICE_ORDER=PCI_BUS_ID   # HF_HUB_OFFLINE=1 only on our own jobs, not the services
log(){ echo "$(date '+%F %T') $*" >> $LOG; }
health(){ for i in $(seq 1 100); do curl -s -m 2 localhost:$1/health | grep -q '"ok"' && return 0; sleep 3; done; return 1; }
llama_kill(){ for p in $(ps -eo pid,args | awk '/[l]lama-server -m/ {print $1}'); do kill $p; done; sleep 5; }
gpu_apps(){ nvidia-smi --query-compute-apps=pid,process_name --format=csv,noheader | grep -vE "soffice|rustdesk" | awk -F, '{print $1}' | paste -sd' '; }
engine_down(){ for p in $(ps -eo pid,args | awk '/[c]ard_engine.py/ && /python/ {print $1}'); do kill $p; log "card engine $p stopped"; done; sleep 3; }
engine_up(){ (cd $S && PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CUDA_VISIBLE_DEVICES=0 HF_HUB_OFFLINE=1 "$@" \
              setsid nohup $PYS card_engine.py > $C/logs/card_engine.log 2>&1 < /dev/null &) ; }
restore(){
  llama_kill
  (cd $APP && ./run_all.sh start >> $LOG 2>&1)
  log "restored: $(cd $APP && ./run_all.sh status 2>/dev/null | grep -cE ' up ') up"
  [ $(date +%H) -lt 7 ] && { (cd $APP && setsid nohup scripts/warm_full_form_plans.sh --until 07:00 --workers 2 >> $APP/Logs/full_form_plans.log 2>&1 < /dev/null &); log "warm job restarted (until 07:00)"; }
  engine_up env CARD_PREFIX=_v13 CARD_WINDOWS=$C/windows_chunks_4h.json "CARD_COVERAGE=31 Oct 2026, 8 PM to midnight (v13 cards)"
  log "card engine started on the 31 Oct v13 cards (1 Nov index follows)"
}
trap restore EXIT

log "start; GPU apps: $(gpu_apps)"
engine_down
for p in $(ps -eo pid,args | awk '/[w]arm_full_form_plans.py/ && /python/ {print $1}'); do kill -TERM $p; log "warm job $p stopped (SIGTERM; plans stay valid 3 days)"; done
log "stopping all services"; (cd $APP && ./run_all.sh stop >> $LOG 2>&1)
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

startE4B(){ (setsid $C/serve.sh 0 11441 $C/models/gemma-4-E4B_q4_0-it.gguf 16 98304 -ctk q8_0 -ctv q8_0 -ub 256 --kv-unified > $C/logs/v14_gpu0.log 2>&1 &)
            (setsid $C/serve.sh 1 11442 $C/models/gemma-4-E4B_q4_0-it.gguf 16 98304 -ctk q8_0 -ctv q8_0 -ub 256 --kv-unified > $C/logs/v14_gpu1.log 2>&1 &)
            health 11441 && health 11442; }
startE4B || { log "E4B not healthy on both GPUs - retry"; llama_kill; startE4B || { log "E4B FAILED twice - abort"; exit 1; }; }
log "E4B up on both GPUs: $(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader | paste -sd' ')"

# --- v14 test: tuning chunks and ad windows side by side on the same 32 slots
t=$(date +%s)
(cd $C && $PY cards_v14.py windows_2026-10-31_22.json v14_e4b_tune40 11441,11442 16 --ids $C/tune40_ids.txt >> $LOG 2>&1) &
(cd $C && $PY cards_v14.py windows_chunks_4h.json v14_adtest 11441,11442 16 --ids $C/v14_adtest_ids.txt >> $LOG 2>&1) &
wait
log "v14 test cards done in $(( $(date +%s) - t )) s"
(cd $C && HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES=0 RR_DEVICE=cuda $PYS score_tune40.py v13=$C/cards_v13_e4b_tune40.jsonl v14=$C/cards_v14_e4b_tune40.jsonl >> $LOG 2>&1)
(cd $C && $PYS v14_check.py >> $LOG 2>&1)
WIN=$($PYS -c "import json; print(json.load(open('$C/v14_verdict.json'))['winner'])" 2>/dev/null)
[ -z "$WIN" ] && { WIN=v13; log "no verdict (check failed) -> v13"; }
log "VERDICT: $WIN"

# --- main run
t=$(date +%s)
if [ "$WIN" = v14 ]; then
  (cd $C && $PY cards_v14.py windows_v4_7h.json v14_main 11441,11442 32 --ids $C/v14_main_ids.txt >> $LOG 2>&1)
  TAGS=v13_31oct,v13_276,v14_adtest,v14_main; PFX=_v14; SKIP=1
else
  (cd $C && $PY cards_v13.py windows_v4_7h.json v13_1nov 11441,11442 32 --ids $C/v14_1nov_todo.txt >> $LOG 2>&1)
  TAGS=v13_31oct,v13_276,v13_1nov; PFX=_v13b; SKIP=0
fi
log "main cards ($WIN) done in $(( $(date +%s) - t )) s"
trap - EXIT; restore

# --- index beside production (GPU 1, ~7 GB free next to indic ASR), then move :5014 to it
t=$(date +%s)
if (cd $S && HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES=1 $PYS cardsearch.py index $TAGS --device cuda --prefix $PFX --reuse _v13 \
      --windows $C/windows_v4_7h.json >> $LOG 2>&1); then
  log "index $PFX done in $(( $(date +%s) - t )) s"
  engine_down
  engine_up env CARD_PREFIX=$PFX CARD_WINDOWS=$C/windows_v4_7h.json CARD_SKIP_ADS=$SKIP \
    "CARD_COVERAGE=31 Oct 2026, 8 PM to midnight, and 1 Nov 2026, 5 PM to 8 PM ($WIN cards)"
  log "card engine started on $PFX (skip ad time: $SKIP)"
else
  log "index $PFX FAILED -- :5014 stays on the 31 Oct v13 cards"
fi
log "all done"
