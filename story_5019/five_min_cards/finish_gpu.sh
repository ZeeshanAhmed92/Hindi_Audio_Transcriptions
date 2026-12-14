#!/bin/bash
# E4B vs Gemma 12B on the 40 labelled tuning chunks (user 2026-11-02 19:30: "dont run qwen3.5 right now, i just want to
# check E4B and gemma 12B comparison"); stops production first, restores it at the end.
# Last field-test layouts on GPU, then Gemma 3 4B QAT with v12, in one production stop (user 2026-11-03 "use gpu, stop services").
# Gemma 3 4B QAT with v12 (user 2026-11-03 "also check google/gemma-3-4b-it ... less time per card with same accuracies of v12"): same settings as the E4B v12 run.
# EXIT trap restores production.
C=/home/mediaplanet/.cache/five_min_cards; APP=/home/mediaplanet/Projects/Hindi_Audio_Transcriptions
PY=/home/mediaplanet/.pyenv/versions/hindi_transcription/bin/python; PYS=/home/mediaplanet/.pyenv/versions/intelli_search/bin/python
LOG=$C/logs/finish_gpu.log; export CUDA_DEVICE_ORDER=PCI_BUS_ID
WIN=$C/windows_2026-10-31_22.json; IDS=$C/tune40_ids.txt
log(){ echo "$(date '+%F %T') $*" >> $LOG; }
health(){ for i in $(seq 1 100); do curl -s -m 2 localhost:$1/health | grep -q '"ok"' && return 0; sleep 3; done; return 1; }
llama_kill(){ for p in $(ps -eo pid,args | awk '/[l]lama-server -m/ {print $1}'); do kill $p; done; sleep 5; }
gpus(){ nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader | paste -sd' '; }
restore(){
  llama_kill
  [ -f $C/models/dhee-nxtgen-qwen3-indic-q8_0.gguf ] && [ -d $C/models/dhee_hf ] && { rm -rf $C/models/dhee_hf; log "Dhee HF copy deleted (GGUF kept)"; }
  (cd $APP && ./run_all.sh start >> $LOG 2>&1)
  log "restored: $(cd $APP && ./run_all.sh status 2>/dev/null | grep -cE ' up ') up"
  (cd $C/sentq && PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CUDA_VISIBLE_DEVICES=0 \
     setsid nohup $PYS card_engine.py > $C/logs/card_engine.log 2>&1 < /dev/null &)
  log "card engine started (old 31 Oct cards)"
}
trap restore EXIT
# Not ours and small, never stopped: LibreOffice (100 MiB) and RustDesk (140 MiB, the remote-desktop session).
gpu_apps(){ nvidia-smi --query-compute-apps=pid,process_name --format=csv,noheader | grep -vE "soffice|rustdesk" | awk -F, '{print $1}' | paste -sd' '; }
for p in $(ps -eo pid,args | awk '/[c]ard_engine.py/ && /python/ {print $1}'); do kill $p; log "card engine $p stopped"; done
log "stopping all services"; (cd $APP && ./run_all.sh stop >> $LOG 2>&1)
for i in $(seq 1 100); do [ -z "$(gpu_apps)" ] && break; sleep 3; done
[ -n "$(gpu_apps)" ] && { log "GPU still busy after stop: $(gpu_apps) -- abort"; exit 1; }
serve(){ llama_kill
  (setsid $C/serve.sh 0 11441 $1 16 98304 -ctk q8_0 -ctv q8_0 -ub 256 --kv-unified > $C/logs/cmp_gpu0.log 2>&1 &)
  (setsid $C/serve.sh 1 11442 $1 16 98304 -ctk q8_0 -ctv q8_0 -ub 256 --kv-unified > $C/logs/cmp_gpu1.log 2>&1 &)
  health 11441 && health 11442; }
run(){ local script=$1 tag=$2; local t=$(date +%s)
  (cd $C && timeout ${T:-900} $PY $script $WIN $tag 11441,11442 32 --ids $IDS >> $LOG 2>&1)
  log "$tag done in $(( $(date +%s) - t )) s: $(grep -h '"pass": 1' $LOG | tail -1 | cut -c1-200)"; }
log "=== start: $(gpus)"
(cd $C && CUDA_VISIBLE_DEVICES=0 ENC_DEVICE=cuda RR_DEVICE=cuda ONLY="names as said,about" timeout 900 $PYS fields_test.py cards_v12_e4b_tune40.jsonl >> $C/logs/fields_test.log 2>&1)
log "field test layouts done on GPU: $(grep -cE 'without names as said|without about' $C/logs/fields_test.log) rows"
serve $C/models/gemma3_4b/gemma-3-4b-it-qat-Q4_0.gguf && { log "Gemma 3 4B up: $(gpus)"; run cards_v12.py v12_g3_4b_tune40; }
log "=== done"
