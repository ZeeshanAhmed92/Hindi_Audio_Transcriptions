#!/bin/bash
# Re-run of v14_nov1.sh's index step (killed 19:04: NpzFile re-read per entry in --reuse, fixed in cardsearch.py):
# 31 Oct + 1 Nov v13 cards -> _v13b on GPU 1 beside indic ASR (offline Hub), then :5014 on both days.
C=/home/mediaplanet/.cache/five_min_cards; S=$C/sentq; PYS=/home/mediaplanet/.pyenv/versions/intelli_search/bin/python
LOG=$C/logs/v14_nov1.log; export CUDA_DEVICE_ORDER=PCI_BUS_ID
log(){ echo "$(date '+%F %T') $*" >> $LOG; }
log "index _v13b retry"; t=$(date +%s)
(cd $S && HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES=1 $PYS cardsearch.py index v13_31oct,v13_276,v13_1nov --device cuda \
   --prefix _v13b --reuse _v13 --windows $C/windows_v4_7h.json >> $LOG 2>&1) || { log "index _v13b retry FAILED"; exit 1; }
log "index _v13b done in $(( $(date +%s) - t )) s"
for p in $(ps -eo pid,args | awk '/[c]ard_engine.py/ && /python/ {print $1}'); do kill $p; log "card engine $p stopped"; done
sleep 3
(cd $S && PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CUDA_VISIBLE_DEVICES=0 HF_HUB_OFFLINE=1 env CARD_PREFIX=_v13b \
   CARD_WINDOWS=$C/windows_v4_7h.json CARD_SKIP_ADS=0 "CARD_COVERAGE=31 Oct 2026, 8 PM to midnight, and 1 Nov 2026, 5 PM to 8 PM (v13 cards)" \
   setsid nohup $PYS card_engine.py > $C/logs/card_engine.log 2>&1 < /dev/null &)
log "card engine started on _v13b"
