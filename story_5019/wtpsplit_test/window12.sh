#!/bin/bash
# PLAN12 GPU window (user 2026-11-26 ~18:05: "stop the production and run the search test ... use both gpus for these tasks
# one by one ... try another gemma model which is bigger and better"). Phases one after another, each on both GPUs:
# 1a 31B gold hours -> 1b 26B gold hours -> R1 winner -> 2 winner splits 14 Nov Indian slot-hours (time cap) -> 3 Sarvam
# pieces + English stories -> 4 story index -> EXIT trap restore (servers down, run_all.sh start, :5014 via
# start_story_engine.sh, failed slots requeued). Launch: setsid ./window12.sh
W=/home/mediaplanet/.cache/wtpsplit_test; BK=/home/mediaplanet/.cache/translate_bakeoff; C=/home/mediaplanet/.cache/five_min_cards
APP=/home/mediaplanet/Projects/Hindi_Audio_Transcriptions
PYS=/home/mediaplanet/.pyenv/versions/intelli_search/bin/python; PYH=/home/mediaplanet/.pyenv/versions/hindi_transcription/bin/python
G12=$C/models/gemma-4-12b-it-qat-q4_0.gguf; G26=$C/models/gemma-4-26B_q4_0-it.gguf; G31=$C/models/gemma-4-31B_q4_0-it.gguf
SARVAM=$BK/models/sarvam-translate.Q8_0.gguf; LOG=$W/logs/window12.log
LANGS="Hindi English Gujarati Telugu Marathi Punjabi Kannada Tamil Bengali Odia"; GOLD_CHARS=575548; CAP=18000
log(){ echo "$(date '+%F %T') [w12] $*" >> $LOG; }
gpus(){ nvidia-smi --query-gpu=index,memory.used --format=csv,noheader | paste -sd' '; }
gpu_apps(){ nvidia-smi --query-compute-apps=pid,process_name --format=csv,noheader | grep -vE "soffice|rustdesk" | awk -F, '{print $1}' | paste -sd' '; }
port_pid(){ ss -ltnp | grep ":$1 " | grep -o "pid=[0-9]*" | cut -d= -f2 | head -1; }
servers_down(){ for p in "$@"; do P=$(port_pid $p); [ -n "$P" ] && kill $P; done; sleep 10; }
up(){ for i in $(seq 1 ${2:-100}); do curl -s -m 3 localhost:$1/health | grep -q ok && return 0; P=$(port_pid $1); [ -z "$P" ] && [ $i -gt 20 ] && return 1; sleep 3; done; return 1; }
smoke(){ R=$(curl -s -m 300 localhost:$1/v1/chat/completions -H 'Content-Type: application/json' -d '{"messages":[{"role":"user","content":"Answer with one word: NEW or SAME. Is a cricket score after a flood report a NEW item?"}],"temperature":0,"max_tokens":5,"chat_template_kwargs":{"enable_thinking":false}}' | grep -o '"content":"[^"]*"' | head -1); [ -n "$R" ] && { log "smoke $1: $R"; return 0; }; log "smoke $1 FAILED"; return 1; }
START=$(date '+%F %T'); T0=$(date +%s)
restore(){
  trap - EXIT TERM INT
  for p in $(pgrep -f "split12[.]py") $(pgrep -f "split14[.]py") $(pgrep -f "english14[.]py") $(pgrep -f "^$PYS story_index[.]py"); do kill $p; done
  servers_down 11480 11481 11490 11491 11460 11461
  (cd $APP && ./run_all.sh start >> $LOG 2>&1)
  log "restored: $(cd $APP && ./run_all.sh status 2>/dev/null | grep -cE ' up ') up"
  (cd $BK && ./start_story_engine.sh >> $LOG 2>&1)
  for i in $(seq 1 40); do curl -s -m 5 localhost:5014/api/health | grep -q reranker && break; sleep 5; done
  log "live :5014 health: $(curl -s -m 5 localhost:5014/api/health | grep -o '"reranker":"[a-z_]*"')"
  sleep 60
  IDS=$(cd $APP && $PYH -c "import db, json; print(json.dumps([r['id'] for r in db.query(\"SELECT id FROM slots WHERE status='error' AND updated_at >= '$START'\")]))")
  if [ "$IDS" != "[]" ]; then log "requeue $IDS: $(curl -s -m 60 -X POST localhost:5003/api/dash/jobs/requeue-failed -H 'Content-Type: application/json' -d "{\"slot_ids\": $IDS}" | cut -c1-120)"
  else log "no slot failed during the stop"; fi
  log "GPUs after restore: $(gpus); window $(( ($(date +%s) - T0) / 60 )) min"
}
grep -q "^179cfb9921270959" $C/models/dl3.log && [ -s $W/s14/units14.json ] && [ -s $SARVAM ] && [ -s $G26 ] || { log "31B not verified / inputs missing -- nothing stopped"; exit 1; }
trap restore EXIT; trap 'log "stopped by signal"; exit 1' TERM INT
log "start; GPU apps: $(gpu_apps); GPUs $(gpus)"
P=$(port_pid 5014); [ -n "$P" ] && { kill $P; log "story engine $P stopped"; }
log "stopping all services"; (cd $APP && ./run_all.sh stop >> $LOG 2>&1)
for i in $(seq 1 100); do [ -z "$(gpu_apps)" ] && break; sleep 3; done
[ -n "$(gpu_apps)" ] && { log "GPU still busy after stop: $(gpu_apps) -- abort"; exit 1; }
log "GPUs free: $(gpus)"

# ---- 1a: Gemma 4 31B, one server over both GPUs
NP31=0
for cfg in "8 65536" "4 32768" "2 16384"; do
  set -- $cfg
  (setsid $C/serve.sh 0,1 11490 $G31 $1 $2 -ctk q8_0 -ctv q8_0 -ub 256 --kv-unified > $W/logs/llama_31b_np$1.log 2>&1 < /dev/null &)
  if up 11490 150 && smoke 11490; then NP31=$1; break; fi
  log "31B np$1 ctx $2 did not come up: $(grep -iE 'error|fail|out of memory' $W/logs/llama_31b_np$1.log | tail -1 | cut -c1-200)"; servers_down 11490
done
W31=0
if [ $NP31 -gt 0 ]; then
  log "31B up np$NP31; GPUs $(gpus); $(grep -iE 'model size|CUDA0 model buffer|CUDA1 model buffer|KV buffer size|n_swa|swa' $W/logs/llama_31b_np$NP31.log | head -6 | tr '\n' ';' | cut -c1-500)"
  t=$(date +%s); NPC=$(( NP31 > 2 ? 2 : 1 )); PX=$(( NP31 / NPC )); [ $PX -lt 1 ] && PX=1
  echo $LANGS | tr ' ' '\n' | timeout 5400 xargs -P $PX -I{} sh -c "cd $W && SPLIT_TAG=31b $PYS split12.py {} regional 11490 $NPC >> $W/logs/split12_31b.log 2>&1"
  W31=$(( $(date +%s) - t )); log "1a 31B done in $W31 s: $(ls $W/seg12/*_31b.json 2>/dev/null | wc -l) of 10 hours; GPUs $(gpus)"
fi
servers_down 11490

# ---- 1b: Gemma 4 26B-A4B, one server over both GPUs
(setsid $C/serve.sh 0,1 11491 $G26 16 98304 -ctk q8_0 -ctv q8_0 -ub 256 --kv-unified > $W/logs/llama_26b.log 2>&1 < /dev/null &)
W26=0
if up 11491 150 && smoke 11491; then
  log "26B up; GPUs $(gpus)"; t=$(date +%s)
  echo $LANGS | tr ' ' '\n' | timeout 2700 xargs -P 10 -I{} sh -c "cd $W && SPLIT_TAG=26b $PYS split12.py {} regional 11491 3 >> $W/logs/split12_26b.log 2>&1"
  W26=$(( $(date +%s) - t )); log "1b 26B done in $W26 s: $(ls $W/seg12/*_26b.json 2>/dev/null | wc -l) of 10 hours; GPUs $(gpus)"
else log "26B did not come up: $(grep -iE 'error|fail|out of memory' $W/logs/llama_26b.log | tail -1 | cut -c1-200)"; fi
servers_down 11491

# ---- R1 winner + phase-2 time cap
(cd $W && $PYS score12.py --winner > $W/logs/score12.txt 2>&1); cat $W/logs/score12.txt >> $LOG
WIN=$(tail -1 $W/logs/score12.txt | grep -o "WINNER=.*" | cut -d= -f2); [ -z "$WIN" ] && WIN=12b
case $WIN in 12b) WALL=559;; 31b) WALL=$W31;; 26b) WALL=$W26;; esac
HOURS=""
for H in "08,09,13,18,19" "08,13,19" "08,19"; do
  CH=$(cd $W && $PYS split14.py 1 1 $H --dry | grep -o "prompt chars [0-9]*" | grep -o "[0-9]*")
  PROJ=$(( WALL * CH / GOLD_CHARS )); log "winner $WIN wall $WALL s; hours $H prompt chars $CH -> projected $PROJ s"
  [ $PROJ -le $CAP ] && { HOURS=$H; break; }
done
[ -z "$HOURS" ] && { HOURS="08,19"; log "even 2 hours exceed the cap -- running 08,19 anyway"; }
TO=$(( PROJ * 13 / 10 )); [ $TO -lt 1800 ] && TO=1800

# ---- 2: winner splits the 14 Nov Indian slot-hours
case $WIN in
  12b) (setsid $C/serve.sh 0 11480 $G12 16 98304 -ctk q8_0 -ctv q8_0 -ub 256 --kv-unified > $W/logs/llama_12b0_p2.log 2>&1 < /dev/null &)
       (setsid $C/serve.sh 1 11481 $G12 16 98304 -ctk q8_0 -ctv q8_0 -ub 256 --kv-unified > $W/logs/llama_12b1_p2.log 2>&1 < /dev/null &)
       up 11480 && up 11481 && smoke 11480 && smoke 11481 || { log "12B servers failed -- abort"; exit 1; }; PORTS=11480,11481; NPP=32;;
  31b) (setsid $C/serve.sh 0,1 11490 $G31 $NP31 $(( NP31 * 8192 )) -ctk q8_0 -ctv q8_0 -ub 256 --kv-unified > $W/logs/llama_31b_p2.log 2>&1 < /dev/null &)
       up 11490 150 && smoke 11490 || { log "31B server failed -- abort"; exit 1; }; PORTS=11490; NPP=$(( NP31 * 2 ));;
  26b) (setsid $C/serve.sh 0,1 11491 $G26 16 98304 -ctk q8_0 -ctv q8_0 -ub 256 --kv-unified > $W/logs/llama_26b_p2.log 2>&1 < /dev/null &)
       up 11491 150 && smoke 11491 || { log "26B server failed -- abort"; exit 1; }; PORTS=11491; NPP=24;;
esac
log "phase 2: $WIN on hours $HOURS, ports $PORTS, $NPP in flight, timeout $TO s; GPUs $(gpus)"; t=$(date +%s)
(cd $W && timeout $TO $PYS split14.py $PORTS $NPP $HOURS >> $W/logs/split14.log 2>&1)
log "phase 2 exit $? in $(( $(date +%s) - t )) s: $(ls $W/s14/seg/*.json 2>/dev/null | wc -l) slot files; $(tail -1 $W/logs/split14.log | cut -c1-200)"
servers_down 11480 11481 11490 11491

# ---- 3: Sarvam pieces + English stories
(setsid $C/serve.sh 0 11460 $SARVAM 16 32768 -ctk q8_0 -ctv q8_0 > $W/logs/llama_sarvam0.log 2>&1 < /dev/null &)
(setsid $C/serve.sh 1 11461 $SARVAM 16 32768 -ctk q8_0 -ctv q8_0 > $W/logs/llama_sarvam1.log 2>&1 < /dev/null &)
up 11460 && up 11461 || { log "sarvam servers failed -- abort"; exit 1; }
t=$(date +%s); (cd $W && timeout 3600 $PYS english14.py 11460,11461 >> $W/logs/english14.log 2>&1)
log "phase 3 exit $? in $(( $(date +%s) - t )) s: $(tail -1 $W/logs/english14.log | cut -c1-200)"
servers_down 11460 11461

# ---- 4: index (Arctic-L-v2 + EmbeddingGemma), GPU 0
t=$(date +%s); (cd $BK && CUDA_VISIBLE_DEVICES=0 STORY_DIR=$W/s14/stories STORY_INDEX_DIR=$W/s14/stories/index timeout 2400 $PYS story_index.py > $W/logs/index14.log 2>&1)
log "phase 4 index exit $? in $(( $(date +%s) - t )) s: $(grep -v -i warn $W/logs/index14.log | tail -1 | cut -c1-200)"
log "window end"
