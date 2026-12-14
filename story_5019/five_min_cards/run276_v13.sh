#!/bin/bash
# v13 speed on the 276-chunk benchmark set (user 2026-11-03 01:08 "go with recommendations": "measure v13's real speed on
# all 276 chunks"). Reuses the E4B servers overnight_v13.sh had already loaded (production already stopped), then restores
# production, the test card engine and the nightly warm job that overnight_v13.sh stopped (its window ends 07:00).
C=/home/mediaplanet/.cache/five_min_cards; APP=/home/mediaplanet/Projects/Hindi_Audio_Transcriptions
PY=/home/mediaplanet/.pyenv/versions/hindi_transcription/bin/python; PYS=/home/mediaplanet/.pyenv/versions/intelli_search/bin/python
LOG=$C/logs/run276_v13.log
log(){ echo "$(date '+%F %T') $*" >> $LOG; }
restore(){
  for p in $(ps -eo pid,args | awk '/[l]lama-server -m/ {print $1}'); do kill $p; done; sleep 5
  (cd $APP && ./run_all.sh start >> $LOG 2>&1)
  log "restored: $(cd $APP && ./run_all.sh status 2>/dev/null | grep -cE ' up ') up"
  (cd $C/sentq && PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CUDA_VISIBLE_DEVICES=0 setsid nohup $PYS card_engine.py > $C/logs/card_engine.log 2>&1 < /dev/null &)
  log "card engine started (old 31 Oct cards)"
  (cd $APP && setsid nohup scripts/warm_full_form_plans.sh --until 07:00 --workers 2 >> $APP/Logs/full_form_plans.log 2>&1 < /dev/null &)
  log "warm job restarted (until 07:00)"
}
trap restore EXIT
log "=== 276-chunk v13 run on the loaded E4B servers: $(nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader | paste -sd' ')"
t=$(date +%s)
(cd $C && timeout 2400 $PY cards_v13.py windows_2026-10-31_22.json v13_276 11441,11442 32 --ids subset_22h_276.txt >> $LOG 2>&1)
log "276 chunks done in $(( $(date +%s) - t )) s"
