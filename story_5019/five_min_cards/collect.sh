#!/bin/bash
# 4-hour benchmark (user 2026-11-01 16:2x): add the 20:00, 22:00, 23:00 hours of 31 Oct to 21:00. Stop all services ->
# per hour: fetch + cut to 5-min pieces (full file deleted) -> transcribe on both GPUs (GPU 1 Indic x3; GPU 0 English +
# a second Indic copy x2 on :5017) -> delete pieces. Then Gemma 4 12B cards on both GPUs -> index all 4 hours on GPU ->
# no-limit search (every entry re-ranked) once sentq/queries2.frozen exists -> EXIT trap restores all 7 services.
C=/home/mediaplanet/.cache/five_min_cards; S=$C/sentq; APP=/home/mediaplanet/Projects/Hindi_Audio_Transcriptions
PY=/home/mediaplanet/.pyenv/versions/hindi_transcription/bin/python; PYS=/home/mediaplanet/.pyenv/versions/intelli_search/bin/python
LOG=$C/logs/collect.log; export CUDA_DEVICE_ORDER=PCI_BUS_ID
log(){ echo "$(date '+%F %T') $*" >> $LOG; }
health(){ for i in $(seq 1 ${2:-100}); do curl -s -m 2 localhost:$1/health | grep -q '"ok"\|"status": *"ok"\|true' && return 0; sleep 3; done; return 1; }
llama_kill(){ for p in $(ps -eo pid,args | awk '/[l]lama-server -m/ {print $1}'); do kill $p; done; sleep 5; }
indic2_kill(){ [ -f $C/logs/indic2.pid ] && kill $(cat $C/logs/indic2.pid) 2>/dev/null; rm -f $C/logs/indic2.pid; sleep 3; }
restore(){ llama_kill; indic2_kill
           (cd $APP && ./run_all.sh stop english indic >> $LOG 2>&1; ./run_all.sh start >> $LOG 2>&1)
           log "restored: $(cd $APP && ./run_all.sh status 2>/dev/null | grep -cE ' up ') up"; }
trap restore EXIT
log "stopping all services"; (cd $APP && ./run_all.sh stop >> $LOG 2>&1)
(cd $APP && ./run_all.sh start english indic >> $LOG 2>&1)
(cd $APP && set -a && . ./.env && set +a && CUDA_VISIBLE_DEVICES=0 INDIC_ASR_PORT=5017 INDIC_ASR_CONCURRENCY=2 \
   setsid nohup indic_asr_service/.venv/bin/python indic_asr_service/app.py > $C/logs/indic2.log 2>&1 < /dev/null & echo $! > $C/logs/indic2.pid)
health 5017 100 && log "indic copy 2 up on GPU 0 :5017 (pid $(cat $C/logs/indic2.pid))" || log "indic copy 2 NOT up"
P2=$(curl -s -m 2 localhost:5017/health >/dev/null && echo ",5017:4")
log "GPUs: $(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader | paste -sd' ')"
for H in 20 22 23; do
  t=$(date +%s)
  (cd $C && $PY fetch_split.py "2026-10-31 $H" 8 --delete-full >> $LOG 2>&1); t2=$(date +%s)
  (cd $C && INDIC_PORTS="5007:6$P2" $PY asr_hours.py slots_2026-10-31_$H.json asr_2026-10-31_$H.jsonl >> $LOG 2>&1)
  log "hour $H: fetch+cut $(( t2 - t )) s, transcription $(( $(date +%s) - t2 )) s"
  rm -f $C/audio/*/${H}00_p*.wav
done
indic2_kill; (cd $APP && ./run_all.sh stop english indic >> $LOG 2>&1)
log "transcription done; disk $(df -h / | tail -1 | awk '{print $4}') free"

# ---- Gemma 4 12B cards, one copy per GPU
(cd $C && $PY build_windows.py windows_chunks_3h.json asr_2026-10-31_20.jsonl asr_2026-10-31_22.jsonl asr_2026-10-31_23.jsonl >> $LOG 2>&1)
(setsid $C/serve.sh 0 11441 $C/models/gemma-4-12b-it-qat-q4_0.gguf 16 98304 -ctk q8_0 -ctv q8_0 -ub 256 > $C/logs/c3h_gpu0.log 2>&1 &)
(setsid $C/serve.sh 1 11442 $C/models/gemma-4-12b-it-qat-q4_0.gguf 16 98304 -ctk q8_0 -ctv q8_0 -ub 256 > $C/logs/c3h_gpu1.log 2>&1 &)
health 11441 100; health 11442 100; log "12B up"; t=$(date +%s)
(cd $C && $PY cards5.py run windows_chunks_3h.json g12_3h 11441,11442 32 400 --v3 >> $LOG 2>&1)
log "cards done in $(( $(date +%s) - t )) s"; llama_kill

# ---- index all 4 hours on GPU
$PY -c "import json; json.dump(json.load(open('$C/windows_chunks_2026-10-31_21.json'))+json.load(open('$C/windows_chunks_3h.json')), open('$C/windows_chunks_4h.json','w'), ensure_ascii=False)"
t=$(date +%s); (cd $S && $PYS cardsearch.py index g12p,g12_3h --device cuda --prefix _4h --windows $C/windows_chunks_4h.json >> $LOG 2>&1)
log "index done in $(( $(date +%s) - t )) s"

# ---- no-limit search (needs the frozen question set)
for i in $(seq 1 120); do [ -f $S/queries2.frozen ] && break; sleep 30; done
if [ -f $S/queries2.frozen ]; then
  t=$(date +%s)
  (cd $S && $PYS search_all.py _4h queries2.json card_out2_a.json --device cuda:0 --part 0/2 >> $LOG 2>&1) &
  (cd $S && $PYS search_all.py _4h queries2.json card_out2_b.json --device cuda:1 --part 1/2 >> $LOG 2>&1)
  wait; log "search done in $(( $(date +%s) - t )) s"
else log "no frozen queries: search skipped"; fi
log "collect done"
