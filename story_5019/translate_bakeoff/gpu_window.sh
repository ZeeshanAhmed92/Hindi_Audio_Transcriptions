#!/bin/bash
# Translation bake-off on BOTH free GPUs (user 2026-11-14: "stop all services, use full gpus, allow the converter and
# check bodhan indic translate"): stop the card engine and all services -> bodhan-ai/indic-translate (Q8_0 GGUF, one
# llama-server per GPU) on the 300-chunk sample -> full-GPU speed passes of Sarvam, Gemma 4 E4B and IndicTrans2 (only
# while the window is under 50 min) -> EXIT trap: services back, card engine back, slots that failed meanwhile requeued.
# Launch with setsid (run_all.sh stop reaps orphans by command line). Log: logs/gpu_window.log
B=/home/mediaplanet/.cache/translate_bakeoff; C=/home/mediaplanet/.cache/five_min_cards
APP=/home/mediaplanet/Projects/Hindi_Audio_Transcriptions
PYS=/home/mediaplanet/.pyenv/versions/intelli_search/bin/python; PYH=/home/mediaplanet/.pyenv/versions/hindi_transcription/bin/python
PY312=/home/mediaplanet/.pyenv/versions/3.12.3/bin/python
LOG=$B/logs/gpu_window.log; export CUDA_DEVICE_ORDER=PCI_BUS_ID HF_HUB_OFFLINE=1
BODHAN=$B/models/bodhan-indic-translate-Q8_0.gguf; SARVAM=$B/models/sarvam-translate.Q8_0.gguf; GEMMA=$C/models/gemma-4-E4B_q4_0-it.gguf
log(){ echo "$(date '+%F %T') $*" >> $LOG; }
gpu_apps(){ nvidia-smi --query-compute-apps=pid,process_name --format=csv,noheader | grep -vE "soffice|rustdesk" | awk -F, '{print $1}' | paste -sd' '; }
port_pid(){ ss -ltnp | grep ":$1 " | grep -o "pid=[0-9]*" | cut -d= -f2; }
servers_up(){ for p in "$@"; do for i in $(seq 1 100); do curl -s -m 3 localhost:$p/health | grep -q ok && break; sleep 3; done; curl -s -m 3 localhost:$p/health | grep -q ok || return 1; done; }
servers_down(){ for p in "$@"; do P=$(port_pid $p); [ -n "$P" ] && kill $P; done; sleep 5; }
START=$(date '+%F %T'); T0=$(date +%s)
restore(){
  servers_down 11460 11461 11462 11463
  (cd $APP && ./run_all.sh start >> $LOG 2>&1)
  log "restored: $(cd $APP && ./run_all.sh status 2>/dev/null | grep -cE ' up ') up"
  $C/engine_up_v13b.sh
  for i in $(seq 1 60); do curl -s -m 3 localhost:5014/api/health | grep -q '"ok"' && break; sleep 5; done
  log "card engine $(curl -s -m 3 localhost:5014/api/health | grep -q '"ok"' && echo up || echo 'NOT up')"
  sleep 60
  IDS=$(cd $APP && $PYH -c "import db, json; print(json.dumps([r['id'] for r in db.query(\"SELECT id FROM slots WHERE status='error' AND updated_at >= '$START'\")]))")
  if [ "$IDS" != "[]" ]; then
    log "requeue $IDS: $(curl -s -m 60 -X POST localhost:5003/api/dash/jobs/requeue-failed -H 'Content-Type: application/json' -d "{\"slot_ids\": $IDS}" | cut -c1-120)"
  else
    log "no slot failed during the stop"
  fi
  log "GPUs after restore: $(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader | paste -sd' '); window $(( ($(date +%s) - T0) / 60 )) min"
}
[ -s $BODHAN ] || { log "no $BODHAN -- nothing stopped"; exit 1; }
trap restore EXIT

log "start; GPU apps: $(gpu_apps)"
for p in $(pgrep -f "^$PYS card_engine.py"); do kill $p; log "card engine $p stopped"; done
log "stopping all services"; (cd $APP && ./run_all.sh stop >> $LOG 2>&1)
for i in $(seq 1 100); do [ -z "$(gpu_apps)" ] && break; sleep 3; done
[ -n "$(gpu_apps)" ] && { log "GPU still busy after stop: $(gpu_apps) -- abort"; exit 1; }
log "GPUs free: $(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader | paste -sd' ')"

# bodhan: 6 at a time per GPU, 6,144 tokens each (longest run = 3,337 tokens in + out)
(setsid $C/serve.sh 0 11460 $BODHAN 6 36864 > $B/logs/llama_bodhan_gpu0.log 2>&1 &)
(setsid $C/serve.sh 1 11461 $BODHAN 6 36864 > $B/logs/llama_bodhan_gpu1.log 2>&1 &)
if servers_up 11460 11461; then
  log "bodhan up; GPUs $(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader | paste -sd' ')"
  log "bodhan smoke: $(curl -s -m 60 localhost:11460/v1/chat/completions -H 'Content-Type: application/json' -d '{"messages":[{"role":"user","content":"Translate the following text into English:\n\nनमस्ते दुनिया, आज मुंबई में बारिश हुई"}],"temperature":0,"max_tokens":60}' | cut -c1-400)"
  t=$(date +%s); (cd $B && $PYS run_llm.py bodhan 11460,11461 bodhan 12 >> $LOG 2>&1)
  log "bodhan done in $(( $(date +%s) - t )) s: $(wc -l < $B/out_bodhan.jsonl) chunks"
else
  log "bodhan servers did not come up -- see logs/llama_bodhan_gpu*.log"
fi
servers_down 11460 11461

# full-GPU speed passes (outputs kept apart: out_*_fullgpu.jsonl), only while the window is short
speed(){ local tag=$1 gguf=$2 style=$3; shift 3
  [ $(( $(date +%s) - T0 )) -gt 3000 ] && { log "$tag speed pass skipped (window > 50 min)"; return; }
  (setsid $C/serve.sh 0 11462 $gguf 6 36864 "$@" > $B/logs/llama_${tag}_gpu0.log 2>&1 &)
  (setsid $C/serve.sh 1 11463 $gguf 6 36864 "$@" > $B/logs/llama_${tag}_gpu1.log 2>&1 &)
  if servers_up 11462 11463; then
    local t=$(date +%s); (cd $B && $PYS run_llm.py ${tag}_fullgpu 11462,11463 $style 12 >> $LOG 2>&1)
    log "$tag full-GPU pass: $(( $(date +%s) - t )) s; GPUs $(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader | paste -sd' ')"
  else log "$tag servers did not come up"; fi
  servers_down 11462 11463; }
speed sarvam $SARVAM sarvam
speed gemma4e4b $GEMMA gemma
if [ $(( $(date +%s) - T0 )) -le 3000 ]; then
  t=$(date +%s); (cd $B && CUDA_VISIBLE_DEVICES=0 TAG=it2_fullgpu BATCH=16 $PY312 run_it2.py >> $LOG 2>&1)
  log "IndicTrans2 full-GPU pass (one GPU, batches of 16): $(( $(date +%s) - t )) s"
fi
log "window work done"
