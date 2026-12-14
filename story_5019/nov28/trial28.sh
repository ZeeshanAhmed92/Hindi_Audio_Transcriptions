#!/bin/bash
# PLAN13 trials (user 2026-11-29 ~16:45: "when we are done with transcription, sat sentences + clip joins stop for story
# splitting, bcz i want to try another light model like gemma-4-12B first then qwen 3.5 9b, gpt oss 20b, then i will
# decide which model to select" + "also add 26B-A4B to the trials"; 31b is taking 7 hours for story splitting for 3 hours audio and 6 hrs for context").
# Started by stop_before_split.sh after window28 has transcribed 28 Nov 20-23 (production still stopped). Waits for SaT +
# clip joins (units28.py), then per model, both GPUs: the 10 gold hours split (wtpsplit_test/split13.py = PLAN12 setup) with
# wall time, and the context step on 300 14 Nov stories (ctxspeed13.py, the 31B prompts) -> score13.py -> restore
# production (run_all.sh start, :5014 as before = 14 Nov), failed slots since the window start requeued.
N=/home/mediaplanet/.cache/nov28; W=/home/mediaplanet/.cache/wtpsplit_test; BK=/home/mediaplanet/.cache/translate_bakeoff
C=/home/mediaplanet/.cache/five_min_cards; APP=/home/mediaplanet/Projects/Hindi_Audio_Transcriptions
PYS=/home/mediaplanet/.pyenv/versions/intelli_search/bin/python; PYH=/home/mediaplanet/.pyenv/versions/hindi_transcription/bin/python
M=$C/models; LOG=$N/logs/window28.log; echo $$ > $N/logs/trial28.pid
export CUDA_DEVICE_ORDER=PCI_BUS_ID HF_HUB_OFFLINE=1 PYTHONUTF8=1
LANGS="Hindi English Gujarati Telugu Marathi Punjabi Kannada Tamil Bengali Odia"
log(){ echo "$(date '+%F %T') [t28] $*" >> $LOG; }
gpus(){ nvidia-smi --query-gpu=index,memory.used --format=csv,noheader | paste -sd' '; }
gpu_apps(){ nvidia-smi --query-compute-apps=pid,process_name --format=csv,noheader | grep -vE "soffice|rustdesk" | awk -F, '{print $1}' | paste -sd' '; }
port_pid(){ ss -ltnp | grep ":$1 " | grep -o "pid=[0-9]*" | cut -d= -f2 | head -1; }
servers_down(){ for p in "$@"; do P=$(port_pid $p); [ -n "$P" ] && kill $P; done; sleep 10; }
up(){ for i in $(seq 1 ${2:-100}); do curl -s -m 3 localhost:$1/health | grep -q ok && return 0; P=$(port_pid $1); [ -z "$P" ] && [ $i -gt 20 ] && return 1; sleep 3; done; return 1; }
smoke(){ R=$(curl -s -m 300 localhost:$1/v1/chat/completions -H 'Content-Type: application/json' -d '{"messages":[{"role":"user","content":"Answer with one word: positive, negative or neutral. A flood destroyed 200 homes."}],"temperature":0,"max_tokens":600,"chat_template_kwargs":{"enable_thinking":false}}' | grep -o '"content":"[^"]*"' | head -1); [ -n "$R" ] && [ "$R" != '"content":""' ] && { log "smoke $1: $R"; return 0; }; log "smoke $1 FAILED"; return 1; }
START='2026-11-29 15:45:46'
restore(){
  trap - EXIT TERM INT
  for p in $(pgrep -f "split13[.]py") $(pgrep -f "ctxspeed13[.]py"); do kill $p; done
  servers_down 11480 11481 11492
  echo "{\"stage\": \"window_production_down\", \"wall_s\": $(( $(date +%s) - $(date -d "$START" +%s) )), \"start\": \"$START\", \"end\": \"$(date '+%F %T')\", \"note\": \"stopped before story splitting (user); model trials\"}" >> $N/timing.jsonl
  (cd $APP && ./run_all.sh start >> $LOG 2>&1)
  log "restored: $(cd $APP && ./run_all.sh status 2>/dev/null | grep -cE ' up ') up"
  (cd $BK && ./start_story_engine.sh >> $LOG 2>&1)
  for i in $(seq 1 60); do curl -s -m 5 localhost:5014/api/health | grep -q reranker && break; sleep 5; done
  log "live :5014: $(curl -s -m 5 localhost:5014/api/health | $PYS -c 'import json,sys; d=json.load(sys.stdin); print(d["stories"], "stories |", d["coverage"][:60])' 2>&1)"
  sleep 60
  IDS=$(cd $APP && $PYH -c "import db, json; print(json.dumps([r['id'] for r in db.query(\"SELECT id FROM slots WHERE status='error' AND updated_at >= '$START'\")]))")
  if [ "$IDS" != "[]" ]; then log "requeue $IDS: $(curl -s -m 60 -X POST localhost:5003/api/dash/jobs/requeue-failed -H 'Content-Type: application/json' -d "{\"slot_ids\": $IDS}" | cut -c1-120)"
  else log "no slot failed during the stop"; fi
  (cd $N && $PYS pipe28.py report >> $LOG 2>&1)
  log "GPUs after restore: $(gpus); production was down $(( ($(date +%s) - $(date -d "$START" +%s)) / 60 )) min"
}
trap restore EXIT; trap 'log "stopped by signal"; exit 1' TERM INT
log "trial28 start (production still stopped); waiting for SaT + clip joins"
for i in $(seq 1 720); do pgrep -f "units28[.]py" > /dev/null || break; sleep 5; done
NS=$(ls $N/units/*.json 2>/dev/null | wc -l)
log "units $NS slots; $(grep -h '"stage": "sat"' $N/timing.jsonl | $PYS -c 'import json,sys; R=[json.loads(l) for l in sys.stdin]; print(len(R), "hours,", sum(r["wall_s"] for r in R), "s summed,", sum(r["edges"] for r in R), "joins,", sum(r["edges_joined"] for r in R), "merged")')"
for i in $(seq 1 60); do [ -z "$(gpu_apps)" ] && break; sleep 3; done
[ -n "$(gpu_apps)" ] && { log "GPU busy: $(gpu_apps) -- abort"; exit 1; }
for f in $M/gemma-4-12b-it-qat-q4_0.gguf $M/gemma-4-26B_q4_0-it.gguf $M/Qwen3.5-9B-Q4_K_M.gguf $M/gpt-oss-20b-MXFP4.gguf; do [ -s $f ] || log "MISSING $f"; done
echo '{}' > $W/s13_times.json

run_model(){   # tag ports extra_split extra_ctx
  local TAG=$1 PORTS=$2; export SPLIT_EXTRA="$3" CTX_EXTRA="$4"
  log "$TAG up on $PORTS; GPUs $(gpus)"; local t=$(date +%s)
  echo $LANGS | tr ' ' '\n' | timeout 3600 xargs -P 10 -I{} sh -c "cd $W && SPLIT_TAG=$TAG $PYS split13.py {} regional $PORTS 3 >> $W/logs/split13_$TAG.log 2>&1"
  local WALL=$(( $(date +%s) - t ))
  $PYS -c "import json; p='$W/s13_times.json'; d=json.load(open(p)); d['$TAG']=$WALL; json.dump(d, open(p,'w'))"
  log "$TAG split: 10 gold hours in $WALL s, $(ls $W/seg13/*_$TAG.json 2>/dev/null | wc -l) of 10 files"
  (cd $W && timeout 1800 $PYS ctxspeed13.py $PORTS 32 $TAG >> $W/logs/ctxspeed13.log 2>&1)
  log "$TAG context: $(tail -1 $W/logs/ctxspeed13.log | cut -c1-300)"
}

# ---- Gemma 4 12B: one server per GPU (PLAN8 / window12 12B setup)
(setsid $C/serve.sh 0 11480 $M/gemma-4-12b-it-qat-q4_0.gguf 16 98304 -ctk q8_0 -ctv q8_0 -ub 256 --kv-unified > $N/logs/llama_t12b0.log 2>&1 < /dev/null &)
(setsid $C/serve.sh 1 11481 $M/gemma-4-12b-it-qat-q4_0.gguf 16 98304 -ctk q8_0 -ctv q8_0 -ub 256 --kv-unified > $N/logs/llama_t12b1.log 2>&1 < /dev/null &)
if up 11480 && up 11481 && smoke 11480 && smoke 11481; then run_model 12b 11480,11481 '{}' '{}'; else log "12B did not come up"; fi
servers_down 11480 11481

# ---- Gemma 4 26B-A4B q4_0 (14.4 GB, 4B active): one server over both GPUs (window12 26B setup); user 11-29 "also add 26B-A4B"
(setsid $C/serve.sh 0,1 11492 $M/gemma-4-26B_q4_0-it.gguf 16 98304 -ctk q8_0 -ctv q8_0 -ub 256 --kv-unified > $N/logs/llama_t26b.log 2>&1 < /dev/null &)
if up 11492 150 && smoke 11492; then run_model 26b 11492 '{}' '{}'
else log "26B-A4B did not come up: $(grep -iE 'error|fail|out of memory' $N/logs/llama_t26b.log | tail -1 | cut -c1-200)"; fi
servers_down 11492

# ---- Qwen3.5-9B Q4_K_M: one server per GPU, thinking off
(setsid $C/serve.sh 0 11480 $M/Qwen3.5-9B-Q4_K_M.gguf 16 98304 -ctk q8_0 -ctv q8_0 -ub 256 --kv-unified > $N/logs/llama_tqwen0.log 2>&1 < /dev/null &)
(setsid $C/serve.sh 1 11481 $M/Qwen3.5-9B-Q4_K_M.gguf 16 98304 -ctk q8_0 -ctv q8_0 -ub 256 --kv-unified > $N/logs/llama_tqwen1.log 2>&1 < /dev/null &)
if up 11480 && up 11481 && smoke 11480 && smoke 11481; then run_model qwen9b 11480,11481 '{}' '{}'
else log "Qwen3.5-9B did not come up: $(grep -iE 'error|fail|unknown' $N/logs/llama_tqwen0.log | tail -1 | cut -c1-200)"; fi
servers_down 11480 11481

# ---- gpt-oss-20b MXFP4 (11.3 GB): one server over both GPUs; it always reasons first -> low effort, room for the answer
(setsid $C/serve.sh 0,1 11492 $M/gpt-oss-20b-MXFP4.gguf 16 98304 -ctk q8_0 -ctv q8_0 -ub 256 --kv-unified --reasoning auto --reasoning-effort low > $N/logs/llama_tgptoss.log 2>&1 < /dev/null &)
if up 11492 150 && smoke 11492; then run_model gptoss20b 11492 '{"max_tokens": 4000}' '{"max_tokens": 1000}'
else log "gpt-oss-20b did not come up: $(grep -iE 'error|fail|unknown' $N/logs/llama_tgptoss.log | tail -1 | cut -c1-200)"; fi
servers_down 11492

(cd $W && $PYS score13.py > $W/logs/score13.txt 2>&1); cat $W/logs/score13.txt >> $LOG
log "trials done"
