#!/bin/bash
# Finish Gemma 4 12B cards for the 31 Oct 21:00 hour on GPU 1 while ingest is idle overnight, in hourly windows:
# queue empty -> stop Indic ASR -> 12B on GPU 1 -> cards (skipping done windows) until HH:58:30 -> Indic back up for
# the next hour's file(s) -> repeat; ends for good by 05:58 (05:00-hour files arrive at 06:00) or when all are done.
C=/home/mediaplanet/.cache/five_min_cards; APP=/home/mediaplanet/Projects/Hindi_Audio_Transcriptions
FINAL=$(date -d "05:58" +%s); LOG=$C/logs/g12_rest.log; PY=~/.pyenv/versions/hindi_transcription/bin/python
export PGHOST=$HOME/pg_hindi_test PGPORT=5433 PGDATABASE=transcriptions
log(){ echo "$(date '+%F %T') $*" >> $LOG; }
busy(){ psql -Atc "select count(*) from slots where status in ('pending','processing','fetching')"; }
todo(){ $PY -c "
import json,glob
done=set()
for f in glob.glob('$C/cards_g12_*.jsonl'):
    for l in open(f):
        r=json.loads(l)
        if not r['card'].get('error'): done.add(r['id'])
print(sum(w['id'] not in done for w in json.load(open('$C/windows_2026-10-31_21.json'))))"; }
indic_up(){ (cd $APP && ./run_all.sh start indic >> $LOG 2>&1); log "indic up: $(curl -s -m 5 localhost:5007/health | head -c 60)"; }
trap 'pk=$(ps -eo pid,args | awk "/[l]lama-server -m .*11442/ {print \$1}"); [ -n "$pk" ] && kill $pk; curl -s -m 3 localhost:5007/health >/dev/null || indic_up; log "exit"' EXIT
run=0
while [ "$(todo)" != 0 ] && [ $(date +%s) -lt $FINAL ]; do
  while [ "$(busy)" != 0 ]; do sleep 20; [ $(date +%s) -ge $FINAL ] && exit 0; done
  cut=$(date -d "$(date +%H):58:30" +%s); [ $cut -le $(( $(date +%s) + 300 )) ] && { sleep 60; continue; }
  [ $cut -gt $FINAL ] && cut=$FINAL
  run=$((run+1)); log "run $run: queue empty, $(todo) windows left; stopping indic until $(date -d @$cut +%T)"
  (cd $APP && ./run_all.sh stop indic >> $LOG 2>&1)
  (setsid $C/serve.sh 1 11442 $C/models/gemma-4-12b-it-qat-q4_0.gguf 16 98304 -ctk q8_0 -ctv q8_0 -ub 256 > $C/logs/g12_rest_server.log 2>&1 &)
  for i in $(seq 1 60); do curl -s -m 2 localhost:11442/health | grep -q '"ok"' && break; sleep 3; done
  skip=$(ls $C/cards_g12_*.jsonl | sed 's|.*/cards_||; s|\.jsonl||' | paste -sd,)
  mins=$(( (cut - $(date +%s) - 120) / 60 ))
  $PY $C/cards5.py run $C/windows_2026-10-31_21.json g12_rest$run 11442 16 $mins --v3 --skip $skip >> $LOG 2>&1
  pk=$(ps -eo pid,args | awk '/[l]lama-server -m .*11442/ {print $1}'); [ -n "$pk" ] && kill $pk; sleep 4
  indic_up; log "run $run done: $(todo) windows left"
  sleep 90
done
log "finished: $(todo) windows left"
