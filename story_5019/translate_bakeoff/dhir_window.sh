#!/bin/bash
# Dhir-5B-A1.7B test on BOTH free GPUs (user 2026-11-23 "download dhir 5b and test it"; plan: up_check/dhir_test/PLAN.txt).
# Nothing live is changed: no index, nothing written to stories/. Stop :5014 + all services -> Dhir Q8_0 on each GPU with the
# live story settings (np16 98304 --kv-unified -ub 256 q8_0 KV) -> (1) Aaj Tak hour split p1 + per-cut check (2) two 14 Nov
# ticks, first pass + per-cut check (3) live context prompt on the 1,004 prepared stories (4) translation of the 300-chunk
# bake-off sample -> EXIT trap: servers down, services back, :5014 on the UNCHANGED stories/index_ctx, failed slots requeued.
# Launch with setsid.
B=/home/mediaplanet/.cache/translate_bakeoff; S=$B/clips_nov14/stories; T=$B/up_check/dhir_test
APP=/home/mediaplanet/Projects/Hindi_Audio_Transcriptions; R=/home/mediaplanet/.cache/dhir
PYS=/home/mediaplanet/.pyenv/versions/intelli_search/bin/python; PYH=/home/mediaplanet/.pyenv/versions/hindi_transcription/bin/python
M=$R/Dhir-5B-A1.7B-Q8_0.gguf
LOG=$B/logs/dhir_window.log; export CUDA_DEVICE_ORDER=PCI_BUS_ID PYTHONUTF8=1 HF_HUB_OFFLINE=1
COV="14 Nov 2026 8-10 AM, 1-2 PM, 6-8 PM, 39 channels, 5-min clips: Sarvam English stories split by Gemma 4 12B + 12B context lines"
log(){ echo "$(date '+%F %T') $*" >> $LOG; }
gpu_apps(){ nvidia-smi --query-compute-apps=pid,process_name --format=csv,noheader | grep -vE "soffice|rustdesk" | awk -F, '{print $1}' | paste -sd' '; }
port_pid(){ ss -ltnp | grep ":$1 " | grep -o "pid=[0-9]*" | cut -d= -f2 | head -1; }
servers_up(){ for p in "$@"; do for i in $(seq 1 100); do curl -s -m 3 localhost:$p/health | grep -q ok && break; sleep 3; done; curl -s -m 3 localhost:$p/health | grep -q ok || return 1; done; }
servers_down(){ for p in "$@"; do P=$(port_pid $p); [ -n "$P" ] && kill $P; done; sleep 5; }
engine(){  # port index-dir log
  (cd $B && CUDA_VISIBLE_DEVICES=0 STORY_ENGINE_PORT=$1 STORY_INDEX_DIR=$2 STORY_QCLEAN=1 STORY_WORDNET=1 STORY_RERANKER=mxbai \
     STORY_COVERAGE="$COV" setsid nohup $PYS story_engine.py > $3 2>&1 < /dev/null &)
  for i in $(seq 1 60); do curl -s -m 3 localhost:$1/api/health | grep -q '"ok"' && break; sleep 5; done
  log "story engine $(curl -s -m 3 localhost:$1/api/health | grep -q '"ok"' && echo up || echo 'NOT up') on :$1 with $2"
}
START=$(date '+%F %T'); T0=$(date +%s)
restore(){
  trap - EXIT TERM INT
  for p in $(pgrep -f "ctxv2[.]py") $(pgrep -f "dhir_ticks[.]py") $(pgrep -f "split[.]py aajtak") $(pgrep -f "verify[.]py seg_aajtak_dhir") $(pgrep -f "run_llm[.]py dhir"); do kill $p; done
  servers_down 11462 11463
  (cd $APP && ./run_all.sh start >> $LOG 2>&1)
  log "restored: $(cd $APP && ./run_all.sh status 2>/dev/null | grep -cE ' up ') up"
  engine 5014 $S/index_ctx $B/logs/story_engine.log
  sleep 60
  IDS=$(cd $APP && $PYH -c "import db, json; print(json.dumps([r['id'] for r in db.query(\"SELECT id FROM slots WHERE status='error' AND updated_at >= '$START'\")]))")
  if [ "$IDS" != "[]" ]; then
    log "requeue $IDS: $(curl -s -m 60 -X POST localhost:5003/api/dash/jobs/requeue-failed -H 'Content-Type: application/json' -d "{\"slot_ids\": $IDS}" | cut -c1-120)"
  else
    log "no slot failed during the stop"
  fi
  log "GPUs after restore: $(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader | paste -sd' '); window $(( ($(date +%s) - T0) / 60 )) min"
}
[ -s $T/prepared.json ] && [ -s $T/ticks.json ] || { log "no prepared inputs -- nothing stopped"; exit 1; }
trap restore EXIT TERM INT

log "start; GPU apps: $(gpu_apps)"
P=$(port_pid 5014); [ -n "$P" ] && { kill $P; log "story engine $P stopped"; }
log "stopping all services"; (cd $APP && ./run_all.sh stop >> $LOG 2>&1)
for i in $(seq 1 100); do [ -z "$(gpu_apps)" ] && break; sleep 3; done
[ -n "$(gpu_apps)" ] && { log "GPU still busy after stop: $(gpu_apps) -- abort"; exit 1; }
log "GPUs free: $(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader | paste -sd' ')"
# user 2026-11-23 "stop all services to finish this ASAP": finish the llama.cpp build with the whole CPU (services are down)
t=$(date +%s)
(cd $R/llama_dhir && LD_LIBRARY_PATH=$R/cuda/lib PATH=$R/cuda/bin:$PATH /home/mediaplanet/.pyenv/versions/hindi_transcription/bin/cmake --build build -j 16 --target llama-server >> $R/build.log 2>&1)
[ -x $R/llama_dhir/build/bin/llama-server ] || { log "llama-server build FAILED (see $R/build.log) -- restoring"; exit 1; }
log "llama-server built in $(( $(date +%s) - t )) s"
for i in $(seq 1 360); do grep -q DONE $R/download.log && break; sleep 5; done
grep -q 864d24e8572c5d781272d740ca9f6b4e56343f496dc59442a44508ebcb8d1945 $R/sha_q8.txt 2>/dev/null || { log "model download not finished or checksum wrong -- restoring"; exit 1; }
log "model checksum OK"

(setsid $R/serve_dhir.sh 0 11462 $M 16 98304 -ctk q8_0 -ctv q8_0 -ub 256 --kv-unified > $B/logs/llama_dhir0.log 2>&1 &)
(setsid $R/serve_dhir.sh 1 11463 $M 16 98304 -ctk q8_0 -ctv q8_0 -ub 256 --kv-unified > $B/logs/llama_dhir1.log 2>&1 &)
if servers_up 11462 11463; then
  log "Dhir up on both GPUs: $(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader | paste -sd' ')"
  cd $B
  t=$(date +%s); timeout 900 $PYS split.py aajtak sarvam_aajtak dhir5b 11462,11463 p1 24 2 8 > $T/run_split.log 2>&1
  log "1a Aaj Tak first pass: exit $? in $(( $(date +%s) - t )) s; $(tail -2 $T/run_split.log | cut -c1-300 | paste -sd' ')"
  t=$(date +%s); timeout 600 $PYS verify.py seg_aajtak_dhir5b_p1.json 11462,11463 16 > $T/run_verify.log 2>&1
  log "1b Aaj Tak per-cut check: exit $? in $(( $(date +%s) - t )) s; $(tail -2 $T/run_verify.log | cut -c1-300 | paste -sd' ')"
  log "1 scores: $($PYS eval_seg.py seg_aajtak_dhir5b_p1.json 2>&1 | tail -1) || $($PYS eval_seg.py seg_aajtak_dhir5b_p1v.json 2>&1 | tail -1)"
  cd $T
  t=$(date +%s); timeout 1200 $PYS dhir_ticks.py 11462,11463 > $T/run_ticks.log 2>&1
  log "2 ticks: exit $? in $(( $(date +%s) - t )) s; $(grep tick $T/run_ticks.log | cut -c1-500 | paste -sd' ')"
  t=$(date +%s); timeout 1800 $PYS ctxv2.py old 11462,11463 32 > $T/run_ctx.log 2>&1
  log "3 context lines x1004: exit $? in $(( $(date +%s) - t )) s; $(tail -1 $T/run_ctx.log | cut -c1-500)"
  cd $B
  t=$(date +%s); timeout 900 $PYS run_llm.py dhir5b 11462,11463 gemma 8 > $T/run_translate.log 2>&1
  log "4 translation 300 chunks: exit $? in $(( $(date +%s) - t )) s; $(tail -1 $T/run_translate.log | cut -c1-300)"
else
  log "Dhir servers did not come up -- see logs/llama_dhir*.log"
fi
log "window work done"
