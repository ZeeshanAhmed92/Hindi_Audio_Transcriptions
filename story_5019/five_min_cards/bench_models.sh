#!/bin/bash
# Card model benchmark (user 2026-11-02: "try dheeyantra/dhee-nxtgen-qwen3-indic ... 10 to 11pm of 31 oct ... use both
# gpus, stop all services, also separate stories", then "more detailed prompt ... dhee-qwen first then other models in
# recommendations" = Gemma 4 E4B, Qwen3-4B; "same 200-300 chunks for all models"):
# stop the 7 services -> Dhee to GGUF q8_0 -> per model: one llama-server per GPU, cards_v6 on the same 276 chunks of
# 31 Oct 22-23 (3 per channel) -> EXIT trap: restore all 7 services and the test card engine (:5014, old cards).
# Order: Gemma 4 E4B, Gemma 4 12B with the same prompt (prompt vs model), Qwen3-4B, Dhee 4B if converted.
C=/home/mediaplanet/.cache/five_min_cards; APP=/home/mediaplanet/Projects/Hindi_Audio_Transcriptions
PY=/home/mediaplanet/.pyenv/versions/hindi_transcription/bin/python; PYS=/home/mediaplanet/.pyenv/versions/intelli_search/bin/python
LOG=$C/logs/bench_models.log; export CUDA_DEVICE_ORDER=PCI_BUS_ID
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
[ -f $QWEN ] || (setsid curl -s -L -C - --retry 5 -o $QWEN.part https://huggingface.co/Qwen/Qwen3-4B-GGUF/resolve/main/Qwen3-4B-Q8_0.gguf \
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
  (cd $C && timeout 900 $PY cards_v6.py $WIN ${tag}_smoke 11441,11442 $((2*np)) --ids $IDS --limit 8 >> $LOG 2>&1)
  log "$tag smoke: $(cat $C/summary_${tag}_smoke.json 2>/dev/null | tr -d '\n ' | cut -c1-300)"
  local t=$(date +%s)
  (cd $C && timeout $((cap*60)) $PY cards_v6.py $WIN $tag 11441,11442 $((2*np)) --ids $IDS >> $LOG 2>&1)
  log "$tag done in $(( $(date +%s) - t )) s (exit $?); peak GPUs: $(gpus)"
  llama_kill
}
run_model v6_e4b   $M/gemma-4-E4B_q4_0-it.gguf 16 98304 40 -ctk q8_0 -ctv q8_0 -ub 256 --kv-unified
run_model v6_g12   $M/gemma-4-12b-it-qat-q4_0.gguf 16 98304 40 -ctk q8_0 -ctv q8_0 -ub 256 --kv-unified
for i in $(seq 1 60); do [ -f $QWEN ] && break; sleep 30; done
run_model v6_qwen3 $QWEN 6 73728 40 -ctk q8_0 -ctv q8_0 -ub 512 --kv-unified
run_model v6_dhee  $DHEE 6 73728 40 -ctk q8_0 -ctv q8_0 -ub 512 --kv-unified
log "=== bench done"
