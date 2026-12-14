#!/bin/bash
# Synonym test drivers (user 2026-11-05 "do it"): restart the :5014 engine with each setting, run para_test.py cold,
# then restore today's settings (cut .35/.32, lower group .04, switches off). Production is not touched.
C=/home/mediaplanet/.cache/five_min_cards; PYS=/home/mediaplanet/.pyenv/versions/intelli_search/bin/python
LOG=$C/logs/para_driver.log
log(){ echo "$(date '+%F %T') $*" >> $LOG; }
up(){ env "$@" $C/engine_up_v13b.sh; sleep 10
      for i in $(seq 1 60); do curl -s -m 3 localhost:5014/api/health | grep -q '"ok"' && return 0; sleep 5; done; return 1; }
run(){ local tag=$1; shift; log "start $tag: $*"; up "$@" || { log "$tag: engine did not come up"; return; }
       (cd $C && $PYS para_test.py $tag >> $C/logs/para_$tag.log 2>&1); log "done $tag"; }
run v0_now
run v1_floor28 CARD_CUT=0.28 CARD_CUT_MULTI=0.28
run v2_floor28_fast CARD_CUT=0.28 CARD_CUT_MULTI=0.28 CARD_SKIP_MATCHED=1 CARD_RR_SUB=16
run v3_floor25_fast CARD_CUT=0.25 CARD_CUT_MULTI=0.25 CARD_SKIP_MATCHED=1 CARD_RR_SUB=16
up; log "restored today's settings: $(curl -s -m 5 localhost:5014/api/health | cut -c1-300)"
log "all done"
