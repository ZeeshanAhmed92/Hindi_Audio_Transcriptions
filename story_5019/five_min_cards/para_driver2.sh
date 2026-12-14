#!/bin/bash
# "Read every candidate" ceiling (user 2026-11-05: "reading only 448 out of 7550 is less, if we read all 7550 entries
# may be we get more relevant results"): A = today's cut + CARD_SKIP_MATCHED=1 CARD_RR_SUB=16, 3 s limit (option 1);
# B = the same reading EVERY candidate (no time limit, no early stop). Then today's settings back.
C=/home/mediaplanet/.cache/five_min_cards; PYS=/home/mediaplanet/.pyenv/versions/intelli_search/bin/python
LOG=$C/logs/para_driver.log
log(){ echo "$(date '+%F %T') $*" >> $LOG; }
up(){ env "$@" $C/engine_up_v13b.sh; sleep 10
      for i in $(seq 1 60); do curl -s -m 3 localhost:5014/api/health | grep -q '"ok"' && return 0; sleep 5; done; return 1; }
run(){ local tag=$1; shift; log "start $tag: $*"; up "$@" || { log "$tag: engine did not come up"; return; }
       (cd $C && $PYS para_test.py $tag >> $C/logs/para_$tag.log 2>&1); log "done $tag"; }
run A_opt1 CARD_SKIP_MATCHED=1 CARD_RR_SUB=16
run B_readall CARD_SKIP_MATCHED=1 CARD_RR_SUB=16 CARD_RR_BUDGET=3600 CARD_STOP_EMPTY=0
up; log "restored today's settings: $(curl -s -m 5 localhost:5014/api/health | cut -c1-200)"
log "all done (2)"
