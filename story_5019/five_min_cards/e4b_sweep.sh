#!/bin/bash
# E4B parallelism sweep + first v8 run (user 2026-11-02 19:15: "we have 2 12gb gpus, utilize both to run as many instances
# of E4B as possible in parallel"). Runs right after bench_v7d.sh's Qwen3.5-9B (production already down), same 192 chunks
# of 31 Oct 22-23 with cards_v7.py per layout; then cards_v8.py on the 40 tuning chunks with the fastest layout; EXIT
# trap restores production. Baseline already measured: 1 server/GPU x 16 slots = 0.354 cards/s (143 chunks).
C=/home/mediaplanet/.cache/five_min_cards; APP=/home/mediaplanet/Projects/Hindi_Audio_Transcriptions
PY=/home/mediaplanet/.pyenv/versions/hindi_transcription/bin/python; PYS=/home/mediaplanet/.pyenv/versions/intelli_search/bin/python
LOG=$C/logs/e4b_sweep.log; export CUDA_DEVICE_ORDER=PCI_BUS_ID
E4B=$C/models/gemma-4-E4B_q4_0-it.gguf; WIN=$C/windows_2026-10-31_22.json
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
# layout <tag> <servers per GPU> <slots per server> <ctx per server>
layout(){
  local tag=$1 per=$2 np=$3 ctx=$4 ports=() k=0
  for g in 0 1; do for s in $(seq 1 $per); do
    local p=$((11440 + 10*g + s)); ports+=($p)
    (setsid $C/serve.sh $g $p $E4B $np $ctx -ctk q8_0 -ctv q8_0 -ub 512 --kv-unified > $C/logs/sweep_${tag}_$p.log 2>&1 &)
  done; done
  for p in "${ports[@]}"; do health $p || { log "$tag: port $p not healthy -- skipped"; llama_kill; return 1; }; done
  log "$tag up (${#ports[@]} servers x $np slots): $(gpus)"
  (cd $C && timeout 1500 $PY cards_v7.py $WIN $tag $(IFS=,; echo "${ports[*]}") $(( ${#ports[@]} * np )) --ids $C/sweep_192.txt >> $LOG 2>&1 &)
  sleep 90; log "$tag mid-run: $(gpus)"
  while ps -eo args | grep -q "[c]ards_v7.py $WIN $tag "; do sleep 10; done
  log "$tag: $(grep -h '"pass": 1' $LOG | tail -1 | cut -c1-200)"
  llama_kill
}
log "=== sweep start: $(gpus)"
layout e4b_1x32 1 32 196608
layout e4b_1x64 1 64 262144
layout e4b_2x32 2 32 131072
best=$($PY - <<'PY'
import json
best = max(("e4b_1x32", "e4b_1x64", "e4b_2x32"), key=lambda t: json.load(open(f"/home/mediaplanet/.cache/five_min_cards/summary_{t}.json"))["passes"][0]["cards_per_s"] if __import__("os").path.exists(f"/home/mediaplanet/.cache/five_min_cards/summary_{t}.json") else 0)
print(best)
PY
)
log "fastest layout: $best"
case $best in e4b_1x32) per=1 np=32 ctx=196608;; e4b_1x64) per=1 np=64 ctx=262144;; *) per=2 np=32 ctx=131072;; esac
ports=()
for g in 0 1; do for s in $(seq 1 $per); do p=$((11440 + 10*g + s)); ports+=($p)
  (setsid $C/serve.sh $g $p $E4B $np $ctx -ctk q8_0 -ctv q8_0 -ub 512 --kv-unified > $C/logs/v8_$p.log 2>&1 &); done; done
for p in "${ports[@]}"; do health $p; done
(cd $C && timeout 900 $PY cards_v8.py $WIN v8_e4b_tune40 $(IFS=,; echo "${ports[*]}") $(( ${#ports[@]} * np )) --ids $C/tune40_ids.txt >> $LOG 2>&1)
log "v8 on the 40 tuning chunks: $(grep -h '"pass": 1' $LOG | tail -1 | cut -c1-200)"
log "=== sweep done"
