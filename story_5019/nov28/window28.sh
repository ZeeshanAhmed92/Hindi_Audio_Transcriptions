#!/bin/bash
# GPU window 28 (user 2026-11-29: "do same for 28 November, time 8PM to 11PM, stop all services, note down time for
# transcription, translation, story splitting, context etc; 5 min clips with 5 sec overlap for next clips; discard all
# data for 14 Nov used for 5019"). All services stopped; both GPUs for each stage in turn; every stage's wall time in
# timing.jsonl (pipe28.py report -> timing_summary.json):
#   per hour 20, 21, 22: fetch + cut (5-min clips, each 5 s early) -> ASR tick by tick (indic + english services only,
#   live layout) -> SaT sentences + clip joins on CPU (units28.py, in the background while the next hour transcribes)
#   -> Gemma 4 31B story split of every slot-hour (split28.py) -> Sarvam English per part + loop retries (english28.py)
#   -> plain index -> 31B context line + tone + category (ctx28.py) -> context index -> parts.json -> gate -> launcher
# EXIT trap: production back (run_all.sh start), :5014 via start_story_engine.sh (28 Nov if the gate passed), failed
# slots requeued. Stop early: kill the PID in logs/window28.pid (restore runs).   Launch: setsid ./window28.sh
N=/home/mediaplanet/.cache/nov28; BK=/home/mediaplanet/.cache/translate_bakeoff; C=/home/mediaplanet/.cache/five_min_cards
APP=/home/mediaplanet/Projects/Hindi_Audio_Transcriptions
PYS=/home/mediaplanet/.pyenv/versions/intelli_search/bin/python; PYH=/home/mediaplanet/.pyenv/versions/hindi_transcription/bin/python
PYW=/home/mediaplanet/venvs/wtpsplit/bin/python
G31=$C/models/gemma-4-31B_q4_0-it.gguf; SARVAM=$BK/models/sarvam-translate.Q8_0.gguf
mkdir -p $N/logs; LOG=$N/logs/window28.log; LIVE=0; echo $$ > $N/logs/window28.pid
export CUDA_DEVICE_ORDER=PCI_BUS_ID HF_HUB_OFFLINE=1 PYTHONUTF8=1
log(){ echo "$(date '+%F %T') [w28] $*" >> $LOG; }
gpus(){ nvidia-smi --query-gpu=index,memory.used --format=csv,noheader | paste -sd' '; }
gpu_apps(){ nvidia-smi --query-compute-apps=pid,process_name --format=csv,noheader | grep -vE "soffice|rustdesk" | awk -F, '{print $1}' | paste -sd' '; }
port_pid(){ ss -ltnp | grep ":$1 " | grep -o "pid=[0-9]*" | cut -d= -f2 | head -1; }
servers_down(){ for p in "$@"; do P=$(port_pid $p); [ -n "$P" ] && kill $P; done; sleep 10; }
up(){ for i in $(seq 1 ${2:-100}); do curl -s -m 3 localhost:$1/health | grep -q ok && return 0; P=$(port_pid $1); [ -z "$P" ] && [ $i -gt 20 ] && return 1; sleep 3; done; return 1; }
smoke(){ R=$(curl -s -m 300 localhost:$1/v1/chat/completions -H 'Content-Type: application/json' -d '{"messages":[{"role":"user","content":"Answer with one word: positive, negative or neutral. A flood destroyed 200 homes."}],"temperature":0,"max_tokens":5,"chat_template_kwargs":{"enable_thinking":false}}' | grep -o '"content":"[^"]*"' | head -1); [ -n "$R" ] && { log "smoke $1: $R"; return 0; }; log "smoke $1 FAILED"; return 1; }
mark(){ echo "{\"stage\": \"$1\", \"wall_s\": $2${3:+, $3}}" >> $N/timing.jsonl; }
START=$(date '+%F %T'); T0=$(date +%s)
restore(){
  trap - EXIT TERM INT
  for p in $(pgrep -f "pipe28[.]py") $(pgrep -f "units28[.]py") $(pgrep -f "split28[.]py") $(pgrep -f "english28[.]py") $(pgrep -f "ctx28[.]py") $(pgrep -f "story_index_ctx[.]py"); do kill $p; done
  servers_down 11460 11461 11490
  mark window_production_down $(( $(date +%s) - T0 )) "\"start\": \"$START\", \"end\": \"$(date '+%F %T')\""
  (cd $APP && ./run_all.sh start >> $LOG 2>&1)
  log "restored: $(cd $APP && ./run_all.sh status 2>/dev/null | grep -cE ' up ') up"
  (cd $BK && ./start_story_engine.sh >> $LOG 2>&1)
  for i in $(seq 1 60); do curl -s -m 5 localhost:5014/api/health | grep -q reranker && break; sleep 5; done
  log "live :5014: $(curl -s -m 5 localhost:5014/api/health | $PYS -c 'import json,sys; d=json.load(sys.stdin); print(d["stories"], "stories, parts", d.get("parts"), "|", d["coverage"][:90])' 2>&1)"
  sleep 60
  IDS=$(cd $APP && $PYH -c "import db, json; print(json.dumps([r['id'] for r in db.query(\"SELECT id FROM slots WHERE status='error' AND updated_at >= '$START'\")]))")
  if [ "$IDS" != "[]" ]; then log "requeue $IDS: $(curl -s -m 60 -X POST localhost:5003/api/dash/jobs/requeue-failed -H 'Content-Type: application/json' -d "{\"slot_ids\": $IDS}" | cut -c1-120)"
  else log "no slot failed during the stop"; fi
  (cd $N && $PYS pipe28.py report >> $LOG 2>&1)
  log "GPUs after restore: $(gpus); window $(( ($(date +%s) - T0) / 60 )) min; went live: $LIVE"
}
[ -s $G31 ] && [ -s $SARVAM ] && [ -x $BK/start_story_engine.sh.nov28 ] && [ ! -e $N/stories/index_ctx ] && [ ! -e $N/asr.jsonl ] || { log "inputs missing or outputs already exist -- nothing stopped"; exit 1; }
trap restore EXIT; trap 'log "stopped by signal"; exit 1' TERM INT
log "start; GPU apps: $(gpu_apps); GPUs $(gpus)"
P=$(port_pid 5014); [ -n "$P" ] && { kill $P; log "story engine $P stopped"; }
log "stopping all services"; (cd $APP && ./run_all.sh stop >> $LOG 2>&1)
for i in $(seq 1 100); do [ -z "$(gpu_apps)" ] && break; sleep 3; done
[ -n "$(gpu_apps)" ] && { log "GPU still busy after stop: $(gpu_apps) -- abort"; exit 1; }
log "GPUs free: $(gpus)"
cd $N

# ---- 1: fetch + ASR per hour (indic + english services only); SaT + clip joins on CPU in the background
(cd $APP && ./run_all.sh start indic english >> $LOG 2>&1)
curl -s -m 5 localhost:5007/health | grep -q '"ok":true' && curl -s -m 5 localhost:5006/health | grep -q '"ok":true' || { log "ASR services not up -- abort"; exit 1; }
log "ASR services up; GPUs $(gpus)"; SATP=""
for h in 20 21 22; do
  t=$(date +%s); $PYS pipe28.py fetch $h >> $LOG 2>&1; log "fetch $h exit $? in $(( $(date +%s) - t )) s"
  t=$(date +%s); $PYS pipe28.py asr $h >> $LOG 2>&1; log "asr $h exit $? in $(( $(date +%s) - t )) s; errors $(grep -c '"ok": false' asr.jsonl)"
  ($PYW units28.py $h 6 >> $N/logs/units_$h.log 2>&1 &); SATP="$SATP $h"
done
(cd $APP && ./run_all.sh stop indic english >> $LOG 2>&1)
log "ASR done; waiting for SaT ($SATP)"
for i in $(seq 1 720); do pgrep -f "units28[.]py" > /dev/null || break; sleep 5; done
NS=$(ls $N/units/*.json 2>/dev/null | wc -l); NSL=$($PYS -c "import json,glob; print(sum(1 for f in glob.glob('$N/slots_*.json') for s in json.load(open(f)) if s.get('pieces')))")
log "units $NS of $NSL slots; edges: $(grep -h '"stage": "sat"' timing.jsonl | $PYS -c 'import json,sys; R=[json.loads(l) for l in sys.stdin]; print(sum(r["edges"] for r in R), "joins,", sum(r["edges_joined"] for r in R), "merged")')"
[ $NS -lt $(( NSL * 95 / 100 )) ] && { log "too few units -- abort"; exit 1; }
for i in $(seq 1 60); do [ -z "$(gpu_apps)" ] && break; sleep 3; done

# ---- 2: Gemma 4 31B story split (both GPUs, one server, np4 x 8192 as PLAN12 phase 2)
(setsid $C/serve.sh 0,1 11490 $G31 4 32768 -ctk q8_0 -ctv q8_0 -ub 256 --kv-unified > $N/logs/llama_31b_split.log 2>&1 < /dev/null &)
up 11490 150 && smoke 11490 || { log "31B (split) did not come up -- abort"; exit 1; }
log "31B up for split; GPUs $(gpus)"; t=$(date +%s)
timeout 43200 $PYS split28.py 11490 8 20,21,22 >> $N/logs/split28.log 2>&1
log "split exit $? in $(( $(date +%s) - t )) s: $(ls seg/*.json 2>/dev/null | wc -l) slot files; $(tail -1 $N/logs/split28.log | cut -c1-200)"
servers_down 11490
[ $(ls seg/*.json 2>/dev/null | wc -l) -lt $(( NS * 95 / 100 )) ] && { log "too few split slots -- abort"; exit 1; }

# ---- 3: Sarvam English per story part (one server per GPU)
(setsid $C/serve.sh 0 11460 $SARVAM 16 32768 -ctk q8_0 -ctv q8_0 > $N/logs/llama_sarvam0.log 2>&1 < /dev/null &)
(setsid $C/serve.sh 1 11461 $SARVAM 16 32768 -ctk q8_0 -ctv q8_0 > $N/logs/llama_sarvam1.log 2>&1 < /dev/null &)
up 11460 && up 11461 || { log "Sarvam did not come up -- abort"; exit 1; }
log "Sarvam up; GPUs $(gpus)"; t=$(date +%s)
timeout 21600 $PYS english28.py 11460,11461 >> $N/logs/english28.log 2>&1
log "translate exit $? in $(( $(date +%s) - t )) s: $(tail -1 $N/logs/english28.log | cut -c1-250)"
servers_down 11460 11461
[ $(ls stories/split/*.json 2>/dev/null | wc -l) -lt $(( NS * 95 / 100 )) ] && { log "too few story files -- abort"; exit 1; }

# ---- 4: plain index (GPU 0) = story vectors for the 31B twins
t=$(date +%s)
(cd $BK && CUDA_VISIBLE_DEVICES=0 STORY_DIR=$N/stories STORY_CTX_DIRS=ctx STORY_INDEX_DIR=$N/stories/index_plain timeout 3600 $PYS story_index_ctx.py > $N/logs/index_plain.log 2>&1); RC=$?
mark index_plain $(( $(date +%s) - t )) "\"log\": \"$(grep -E 'stories,' $N/logs/index_plain.log | head -1)\""
log "plain index exit $RC in $(( $(date +%s) - t )) s: $(grep -E 'stories,|built' $N/logs/index_plain.log | tr '\n' ' ')"
[ -s $N/stories/index_plain/meta.json ] || { log "plain index missing -- abort"; exit 1; }

# ---- 5: 31B context line + tone + category for every news story (np8 x 2048 unified, window13 setup)
NP=0
for cfg in "8 16384" "4 16384"; do
  set -- $cfg
  (setsid $C/serve.sh 0,1 11490 $G31 $1 $2 -ctk q8_0 -ctv q8_0 -ub 256 --kv-unified > $N/logs/llama_31b_ctx_np$1.log 2>&1 < /dev/null &)
  if up 11490 150 && smoke 11490; then NP=$1; break; fi
  log "31B np$1 did not come up"; servers_down 11490
done
[ $NP = 0 ] && { log "31B (context) did not come up -- abort"; exit 1; }
log "31B up for context np$NP; GPUs $(gpus)"; t=$(date +%s)
timeout 43200 $PYS ctx28.py run 11490 $(( NP * 2 )) >> $N/logs/ctx28.log 2>&1
log "context exit $? in $(( $(date +%s) - t )) s: $(tail -1 $N/logs/ctx28.log | cut -c1-250)"
servers_down 11490

# ---- 6: context index (unchanged passages reuse the plain vectors) + parts
t=$(date +%s)
(cd $BK && CUDA_VISIBLE_DEVICES=0 STORY_DIR=$N/stories STORY_CTX_DIRS=ctx STORY_INDEX_DIR=$N/stories/index_ctx STORY_REUSE_INDEX=$N/stories/index_plain timeout 3600 $PYS story_index_ctx.py > $N/logs/index_ctx.log 2>&1)
mark index $(( $(date +%s) - t )) "\"log\": \"$(grep -E 'reused' $N/logs/index_ctx.log | head -1)\""
log "context index in $(( $(date +%s) - t )) s: $(grep -E 'stories,|reused|built' $N/logs/index_ctx.log | tr '\n' ' ')"
$PYS parts28.py $N/stories/index_ctx >> $LOG 2>&1

# ---- 7: gate -> launcher
if $PYS - >> $LOG 2>&1 <<EOF
import json, sys
m = json.load(open("$N/stories/index_ctx/meta.json")); P = json.load(open("$N/stories/index_ctx/parts.json"))
news = [x for x in m if x["type"] == "news" and x["text"].strip()]
tone = sum(bool(x["tone"]) for x in news) / max(1, len(news)); ctx = sum(bool(x["context"]) for x in news) / max(1, len(news))
parts = sum(bool(p) for x, p in zip(m, P) if x["text"].strip()) / max(1, sum(bool(x["text"].strip()) for x in m))
slots = len({x["slot"] for x in m})
print(f"gate: {len(m)} stories in {slots} slots, news {len(news)}, tone {tone:.1%}, context {ctx:.1%}, parts {parts:.1%}")
sys.exit(0 if slots >= 0.95 * $NS and tone >= 0.95 and ctx >= 0.95 and parts >= 0.99 else 1)
EOF
then
  cp -p $BK/start_story_engine.sh $BK/start_story_engine.sh.bak_before_nov28_2026-11-29 && cp $BK/start_story_engine.sh.nov28 $BK/start_story_engine.sh && LIVE=1
  log "gate PASSED: launcher switched to 28 Nov"
else
  log "gate FAILED: :5014 stays on the 14 Nov stories"
fi
log "all stages done"
