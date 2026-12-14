#!/bin/bash
# Rebuild the v13 index after v13_31oct.sh's index step died at 05:00 (a DNS blip while EmbeddingGemma checked the Hub):
# offline Hub, on GPU 1 beside the indic ASR (GPU 0 is full with production), then move the :5014 card engine to v13.
C=/home/mediaplanet/.cache/five_min_cards; S=$C/sentq; PYS=/home/mediaplanet/.pyenv/versions/intelli_search/bin/python
LOG=$C/logs/v13_31oct.log; export CUDA_DEVICE_ORDER=PCI_BUS_ID HF_HUB_OFFLINE=1
log(){ echo "$(date '+%F %T') $*" >> $LOG; }
log "index retry (offline Hub, GPU 1)"
t=$(date +%s)
(cd $S && CUDA_VISIBLE_DEVICES=1 $PYS cardsearch.py index v13_31oct,v13_276 --device cuda --prefix _v13 \
   --windows $C/windows_chunks_4h.json >> $LOG 2>&1) || { log "index retry FAILED"; exit 1; }
log "index retry done in $(( $(date +%s) - t )) s"
for p in $(ps -eo pid,args | awk '/[c]ard_engine.py/ && /python/ {print $1}'); do kill $p; log "card engine $p stopped"; done
sleep 3
(cd $S && PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CUDA_VISIBLE_DEVICES=0 HF_HUB_OFFLINE=1 env CARD_PREFIX=_v13 \
   CARD_WINDOWS=$C/windows_chunks_4h.json "CARD_COVERAGE=31 Oct 2026, 8 PM to midnight (v13 cards)" \
   setsid nohup $PYS card_engine.py > $C/logs/card_engine.log 2>&1 < /dev/null &)
log "card engine started on the v13 cards"
