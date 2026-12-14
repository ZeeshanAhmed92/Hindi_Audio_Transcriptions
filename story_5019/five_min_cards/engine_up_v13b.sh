#!/bin/bash
# Start the :5014 card engine on the 31 Oct + 1 Nov v13 index (_v13c: story times on database segments, fix_starts.py) with the names-first second net (user 2026-11-03 "do it"),
# every rare word searching on its own (WORDNET_ANY_WORD=1, user 20:30 "i want in general"); round-2 sound rules off.
# Lower-confidence group from 0.04 (user 2026-11-04 01:05 "make it live, if i feel useful then i will keep it otherwise will revert to 0.07"); revert: CARD_RR_LOW=0.07 ./engine_up_v13b.sh
# Option 1 + progressive reading (user 2026-11-06 "go for it"): skip matched chunks, length-sorted batches of 32, first results after ~3 s then reading on to the best 4,000 candidates; old one-shot: CARD_PROGRESSIVE=0 CARD_SKIP_MATCHED=0 CARD_RR_SUB=0
# Stops a running engine by PID first (matching on the python process only, never on a shell's command line).
C=/home/mediaplanet/.cache/five_min_cards; PYS=/home/mediaplanet/.pyenv/versions/intelli_search/bin/python
for p in $(pgrep -f "^$PYS card_engine.py"); do kill $p; done; sleep 3
cd $C/sentq && PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CUDA_VISIBLE_DEVICES=0 CUDA_DEVICE_ORDER=PCI_BUS_ID \
  HF_HUB_OFFLINE=1 setsid nohup env CARD_PREFIX=_v13c CARD_WINDOWS=$C/windows_v4_7h.json CARD_SKIP_ADS=0 CARD_RR_LOW=${CARD_RR_LOW:-0.04} CARD_CUT=${CARD_CUT:-0.35} CARD_CUT_MULTI=${CARD_CUT_MULTI:-0.32} CARD_SKIP_MATCHED=${CARD_SKIP_MATCHED:-1} CARD_RR_SUB=${CARD_RR_SUB:-32} CARD_PROGRESSIVE=${CARD_PROGRESSIVE:-1} CARD_CAP=${CARD_CAP:-4000} \
  WORDNET_NAMES_FIRST=1 WORDNET_ANY_WORD=1 WORDNET_V2=0 "CARD_COVERAGE=31 Oct 2026, 8 PM to midnight, and 1 Nov 2026, 5 PM to 8 PM (v13 cards)" \
  $PYS card_engine.py > $C/logs/card_engine.log 2>&1 < /dev/null &
echo "$(date '+%F %T') card engine (re)started on _v13c with the any-word second net" >> $C/logs/v14_nov1.log
