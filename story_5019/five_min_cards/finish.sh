#!/bin/bash
# Second half of the 4-hour benchmark after the 18:11 card failure: 12B cards (one copy per GPU) for the 3 new hours ->
# retry failed cards once -> index all 4 hours on GPU -> no-limit search -> EXIT trap restores all 7 services.
C=/home/mediaplanet/.cache/five_min_cards; S=$C/sentq; APP=/home/mediaplanet/Projects/Hindi_Audio_Transcriptions
PY=/home/mediaplanet/.pyenv/versions/hindi_transcription/bin/python; PYS=/home/mediaplanet/.pyenv/versions/intelli_search/bin/python
LOG=$C/logs/finish.log; export CUDA_DEVICE_ORDER=PCI_BUS_ID
log(){ echo "$(date '+%F %T') $*" >> $LOG; }
health(){ for i in $(seq 1 100); do curl -s -m 2 localhost:$1/health | grep -q '"ok"' && return 0; sleep 3; done; return 1; }
llama_kill(){ for p in $(ps -eo pid,args | awk '/[l]lama-server -m/ {print $1}'); do kill $p; done; sleep 5; }
restore(){ llama_kill; (cd $APP && ./run_all.sh start >> $LOG 2>&1)
           log "restored: $(cd $APP && ./run_all.sh status 2>/dev/null | grep -cE ' up ') up"; }
trap restore EXIT
start12(){ (setsid $C/serve.sh 0 11441 $C/models/gemma-4-12b-it-qat-q4_0.gguf 16 98304 -ctk q8_0 -ctv q8_0 -ub 256 > $C/logs/f_gpu0.log 2>&1 &)
           (setsid $C/serve.sh 1 11442 $C/models/gemma-4-12b-it-qat-q4_0.gguf 16 98304 -ctk q8_0 -ctv q8_0 -ub 256 > $C/logs/f_gpu1.log 2>&1 &)
           health 11441 && health 11442; }
log "GPU apps before: $(nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader | paste -sd' ')"
start12 || { log "12B not healthy on both GPUs - retry"; llama_kill; start12 || { log "12B FAILED twice - abort"; exit 1; }; }
log "12B up on both GPUs: $(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader | paste -sd' ')"
t=$(date +%s)
(cd $C && $PY cards5.py run windows_chunks_3h.json g12_3h 11441,11442 32 400 --v3 >> $LOG 2>&1)
log "cards pass 1 done in $(( $(date +%s) - t )) s"
curl -s -m 2 localhost:11441/health | grep -q ok && curl -s -m 2 localhost:11442/health | grep -q ok || { log "a server died - restarting"; llama_kill; start12; }
(cd $C && $PY cards5.py run windows_chunks_3h.json g12_3h_retry 11441,11442 16 60 --v3 --skip g12_3h >> $LOG 2>&1)
log "retry pass done; total $(( $(date +%s) - t )) s"; llama_kill
$PY -c "import json; json.dump(json.load(open('$C/windows_chunks_2026-10-31_21.json'))+json.load(open('$C/windows_chunks_3h.json')), open('$C/windows_chunks_4h.json','w'), ensure_ascii=False)"
t=$(date +%s); (cd $S && $PYS cardsearch.py index g12p,g12_3h,g12_3h_retry --device cuda --prefix _4h --windows $C/windows_chunks_4h.json >> $LOG 2>&1)
log "index done in $(( $(date +%s) - t )) s"
t=$(date +%s)
(cd $S && $PYS search_all.py _4h queries2.json card_out2_a.json --device cuda:0 --part 0/2 >> $LOG 2>&1) &
(cd $S && $PYS search_all.py _4h queries2.json card_out2_b.json --device cuda:1 --part 1/2 >> $LOG 2>&1)
wait; log "search done in $(( $(date +%s) - t )) s"
log "finish done"
