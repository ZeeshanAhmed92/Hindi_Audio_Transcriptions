#!/bin/bash
# User 2026-11-29 16:00: "when we are done with transcription, sat sentences + clip joins, stop for story splitting" ->
# kill window28.sh (-9: no restore) the moment it logs "ASR done" (it has stopped the ASR services; units28 keeps running
# on its own), then hand over to trial28.sh (model trials + restore); if that is not there, restore production now.
N=/home/mediaplanet/.cache/nov28; L=$N/logs/window28.log; P=$(cat $N/logs/window28.pid)
log(){ echo "$(date '+%F %T') [stop] $*" >> $L; }
until grep -qE "ASR done; waiting for SaT|abort|nothing stopped" $L || ! kill -0 $P 2>/dev/null; do sleep 2; done
if grep -q "ASR done; waiting for SaT" $L && kill -0 $P 2>/dev/null; then
  kill -9 $P; log "window28 stopped before story splitting (user); units28 left running"
  if [ -x $N/trial28.sh ]; then (cd $N && setsid nohup ./trial28.sh > $N/logs/trial28_stdout.txt 2>&1 < /dev/null &); log "trial28.sh started"
  else log "no trial28.sh -- restoring production"; (cd /home/mediaplanet/Projects/Hindi_Audio_Transcriptions && ./run_all.sh start >> $L 2>&1); (cd /home/mediaplanet/.cache/translate_bakeoff && ./start_story_engine.sh >> $L 2>&1); fi
fi
