#!/bin/bash
# Story-first card benchmark (user 2026-11-02 "switch": v6 still made one item per 30-second line on Gemma 4 E4B):
# same as bench_models.sh with cards_v7.py (transcript as running text, stories by their first words), same 276
# chunks of 31 Oct 22-23. Gemma 4 E4B's remaining chunks (its run was stopped at 134/276 by mistake; user: "dont
# stop gemma e4b"), Qwen3-4B, then Dhee 4B if converted (user: "stop gemma 12B ... right now run qwen 3-4b and
# dhee-qwen"; Gemma 12B later on request). EXIT trap restores production.
C=/home/mediaplanet/.cache/five_min_cards; APP=/home/mediaplanet/Projects/Hindi_Audio_Transcriptions
PY=/home/mediaplanet/.pyenv/versions/hindi_transcription/bin/python; PYS=/home/mediaplanet/.pyenv/versions/intelli_search/bin/python
LOG=$C/logs/bench_v7c.log; export CUDA_DEVICE_ORDER=PCI_BUS_ID
M=$C/models; DHEE=$M/dhee-nxtgen-qwen3-indic-q8_0.gguf; QWEN=$M/Qwen3-4B-Q8_0.gguf
IDS=$C/subset_22h_276.txt; WIN=$C/windows_2026-10-31_22.json
log(){ echo "$(date '+%F %T') $*" >> $LOG; }
health(){ for i in $(seq 1 100); do curl -s -m 2 localhost:$1/health | grep -q '"ok"' && return 0; sleep 3; done; return 1; }
llama_kill(){ for p in $(ps -eo pid,args | awk '/[l]lama-server -m/ {print $1}'); do kill $p; done; sleep 5; }
# Not ours and small, never stopped: LibreOffice (100 MiB) and RustDesk (140 MiB, the remote-desktop session).
gpu_apps(){ nvidia-smi --query-compute-apps=pid,process_name --format=csv,noheader | grep -vE "soffice|rustdesk" | awk -F, '{print $1}' | paste -sd' '; }
gpus(){ nvidia-smi --query-gpu=index,memory.used --format=csv,noheader | paste -sd' '; }
restore(){
  llama_kill
  for p in $(ps -eo pid,args | awk '/[Q]wen3-4B-Q8_0.gguf.part/ {print $1}'); do kill $p; done
  [ -f $DHEE ] && [ $(stat -c %s $DHEE) -gt 3500000000 ] && [ -d $M/dhee_hf ] && { rm -rf $M/dhee_hf; log "Dhee HF copy deleted (GGUF kept)"; }
  # ingest throttles to one worker under 20 GiB free on / ("one worker" = disk floor): the Qwen file is re-downloadable
  if [ $(df --output=avail -BG / | tail -1 | tr -dc 0-9) -lt 21 ]; then
    rm -f $QWEN $QWEN.part; log "Qwen3-4B GGUF deleted to keep / above the 20 GiB ingest floor ($(df -h / | awk 'NR==2 {print $4}') free)"
  fi
  (cd $APP && ./run_all.sh start >> $LOG 2>&1)
  log "restored: $(cd $APP && ./run_all.sh status 2>/dev/null | grep -cE ' up ') up"
  (cd $C/sentq && PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CUDA_VISIBLE_DEVICES=0 \
     setsid nohup $PYS card_engine.py > $C/logs/card_engine.log 2>&1 < /dev/null &)
  log "card engine started (old 31 Oct cards)"
}
trap restore EXIT

log "=== start; GPU apps: $(gpu_apps)"
for p in $(ps -eo pid,args | awk '/[c]ard_engine.py/ && /python/ {print $1}'); do kill $p; log "card engine $p stopped"; done
log "stopping all services"; (cd $APP && ./run_all.sh stop >> $LOG 2>&1)
for i in $(seq 1 100); do [ -z "$(gpu_apps)" ] && break; sleep 3; done
if [ -n "$(gpu_apps)" ]; then
  for p in $(gpu_apps); do log "GPU still used by $p: $(ps -o args= -p $p | cut -c1-200)"; done
  for p in $(gpu_apps); do
    ps -o args= -p $p | grep -qE "Hindi_Audio_Transcriptions|indic_asr|english_asr|translit|translate|related|hsearch|app.py" \
      && { kill $p; log "stopped leftover $p"; }
  done
  sleep 20
  [ -n "$(gpu_apps)" ] && { log "GPU still busy after stop: $(gpu_apps) -- abort"; exit 1; }
fi
log "GPUs free: $(gpus)"

# Qwen3-4B downloads while the first models run (services are down, so the 20 GiB disk floor does not bite).
[ -f $QWEN ] || ps -eo args | grep -q '[Q]wen3-4B-Q8_0.gguf.part' || (setsid curl -s -L -C - --retry 5 -o $QWEN.part https://huggingface.co/Qwen/Qwen3-4B-GGUF/resolve/main/Qwen3-4B-Q8_0.gguf \
                 > $C/logs/qwen_download.log 2>&1 < /dev/null && mv $QWEN.part $QWEN &)

# Dhee runs only if its GGUF was made separately (the converter needs a permission rule the user adds); it is
# Qwen3-4B fine-tuned (same architecture, size, tokenizer), so Qwen3-4B gives its speed meanwhile.

# run_model <tag> <gguf> <parallel per GPU> <ctx per GPU> <minutes cap> [llama-server args]
run_model(){
  local tag=$1 gguf=$2 np=$3 ctx=$4 cap=$5; shift 5
  [ -f "$gguf" ] || { log "$tag: no model file $gguf -- skipped"; return; }
  (setsid $C/serve.sh 0 11441 $gguf $np $ctx "$@" > $C/logs/${tag}_gpu0.log 2>&1 &)
  (setsid $C/serve.sh 1 11442 $gguf $np $ctx "$@" > $C/logs/${tag}_gpu1.log 2>&1 &)
  if ! { health 11441 && health 11442; }; then log "$tag: server not healthy -- skipped"; llama_kill; return; fi
  log "$tag up: $(gpus)"
  [ "${SMOKE:-1}" = 1 ] && (cd $C && timeout 900 $PY cards_v7.py $WIN ${tag}_smoke 11441,11442 $((2*np)) --ids ${RUN_IDS:-$IDS} --limit 8 >> $LOG 2>&1)
  log "$tag smoke: $(cat $C/summary_${tag}_smoke.json 2>/dev/null | tr -d '\n ' | cut -c1-300)"
  local t=$(date +%s)
  (cd $C && timeout $((cap*60)) $PY cards_v7.py $WIN $tag 11441,11442 $((2*np)) --ids ${RUN_IDS:-$IDS} >> $LOG 2>&1)
  log "$tag done in $(( $(date +%s) - t )) s (exit $?); peak GPUs: $(gpus)"
  llama_kill
}
RUN_IDS=$C/subset_e4b_rest.txt SMOKE=0 run_model v7_e4b_rest $M/gemma-4-E4B_q4_0-it.gguf 16 98304 40 -ctk q8_0 -ctv q8_0 -ub 256 --kv-unified
run_model v7_qwen3 $QWEN 6 73728 40 -ctk q8_0 -ctv q8_0 -ub 512 --kv-unified
# the user converts Dhee by hand (the converter needs their permission): wait while a conversion is under way
for i in $(seq 1 60); do [ -f $DHEE ] && break; [ -f $DHEE.part ] || ps -eo args | grep -q '[c]onvert_hf_to_gguf' || break; sleep 30; done
run_model v7_dhee  $DHEE 6 73728 40 -ctk q8_0 -ctv q8_0 -ub 512 --kv-unified
log "=== bench done"
