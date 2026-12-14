#!/bin/bash
# Navarasa 2.0 test (user 2026-11-02 21:45: "i wanna test Telugu-LLM-Labs/Indic-gemma-7b-finetuned-sft-Navarasa-2.0 on
# both gpus, see its performance"): waits for the GGUF download, stops production, Navarasa Q4_K_M on both GPUs
# (5 slots each: Gemma 7B keeps 16 KV heads, ~0.25 MB of KV per token), v9 prompt in its Alpaca format
# (cards_navarasa.py) on the 40 tuning chunks after a 4-chunk smoke test, then restores production.
C=/home/mediaplanet/.cache/five_min_cards; APP=/home/mediaplanet/Projects/Hindi_Audio_Transcriptions
PY=/home/mediaplanet/.pyenv/versions/hindi_transcription/bin/python; PYS=/home/mediaplanet/.pyenv/versions/intelli_search/bin/python
LOG=$C/logs/navarasa_test.log; export CUDA_DEVICE_ORDER=PCI_BUS_ID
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
until [ "$(stat -c %s $C/models/navarasa/Q4_K_M.gguf.part 2>/dev/null)" = "5329758592" ] || [ -f $C/models/navarasa/Q4_K_M.gguf ]; do
  ps -eo args | grep -q "[Q]4_K_M.gguf.part" || { echo "$(date '+%F %T') download stopped short -- nothing stopped" >> $LOG; exit 1; }; sleep 30; done
[ -f $C/models/navarasa/Q4_K_M.gguf ] || mv $C/models/navarasa/Q4_K_M.gguf.part $C/models/navarasa/Q4_K_M.gguf
log "Navarasa GGUF ready ($(du -h $C/models/navarasa/Q4_K_M.gguf | cut -f1))"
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
  (cd $C && timeout ${T:-900} $PY $script $WIN $tag 11441,11442 ${WK:-32} --ids $IDS >> $LOG 2>&1)
  log "$tag done in $(( $(date +%s) - t )) s: $(grep -h '"pass": 1' $LOG | tail -1 | cut -c1-200)"; }
NAV=$C/models/navarasa/Q4_K_M.gguf
log "=== start: $(gpus)"
serve_nav(){ llama_kill
  (setsid $C/serve.sh 0 11441 $NAV 5 22528 -ctk q8_0 -ctv q8_0 -ub 512 --kv-unified > $C/logs/nav_gpu0.log 2>&1 &)
  (setsid $C/serve.sh 1 11442 $NAV 5 22528 -ctk q8_0 -ctv q8_0 -ub 512 --kv-unified > $C/logs/nav_gpu1.log 2>&1 &)
  health 11441 && health 11442; }
serve_nav || { log "Navarasa server not healthy (see nav_gpu0.log) -- abort"; exit 1; }
log "Navarasa up: $(gpus)"
(cd $C && timeout 600 $PY cards_navarasa.py $WIN nav_smoke 11441,11442 10 --ids $IDS --limit 4 >> $LOG 2>&1)
ok=$($PY -c "import json; s=json.load(open('$C/summary_nav_smoke.json')); print(4 - len(s['left_without_good_card']))" 2>/dev/null || echo 0)
log "smoke: $ok of 4 chunks with a good card"
[ "$ok" -ge 1 ] || { log "no valid card in the smoke test -- skipping the 40-chunk run"; exit 0; }
T=1200 WK=10 run cards_navarasa.py nav_v9_tune40
log "=== done"
