#!/bin/bash
# GPU window 13 (user 2026-11-27: "do these all using gemma 31B, utilize both gpus, stop production then let me know"):
# Gemma 4 31B over both GPUs writes tone + category + context line for the 3,215 news stories of the 81 slot-hours split
# by 31B (ctx31.py = ctxpipe.py prompt) -> index rebuild (new passages encoded on GPU 0) -> gate verify13.py -> only if it
# passes: new alerts DB + launcher start_story_engine.sh.31bctx. EXIT trap restore: production up, :5014 via the launcher,
# alerts carry-over (viewed + first found_at), failed slots requeued.   Launch: setsid ./window13.sh
W=/home/mediaplanet/.cache/wtpsplit_test; BK=/home/mediaplanet/.cache/translate_bakeoff; C=/home/mediaplanet/.cache/five_min_cards
APP=/home/mediaplanet/Projects/Hindi_Audio_Transcriptions
PYS=/home/mediaplanet/.pyenv/versions/intelli_search/bin/python; PYH=/home/mediaplanet/.pyenv/versions/hindi_transcription/bin/python
G31=$C/models/gemma-4-31B_q4_0-it.gguf; LOG=$W/logs/window13.log
NEWIX=$BK/clips_nov14/stories/index_ctx_31b_ctx; NEWDB=$BK/story_alerts_31b_ctx.sqlite; LIVE=0
log(){ echo "$(date '+%F %T') [w13] $*" >> $LOG; }
gpus(){ nvidia-smi --query-gpu=index,memory.used --format=csv,noheader | paste -sd' '; }
gpu_apps(){ nvidia-smi --query-compute-apps=pid,process_name --format=csv,noheader | grep -vE "soffice|rustdesk" | awk -F, '{print $1}' | paste -sd' '; }
port_pid(){ ss -ltnp | grep ":$1 " | grep -o "pid=[0-9]*" | cut -d= -f2 | head -1; }
servers_down(){ for p in "$@"; do P=$(port_pid $p); [ -n "$P" ] && kill $P; done; sleep 10; }
up(){ for i in $(seq 1 ${2:-100}); do curl -s -m 3 localhost:$1/health | grep -q ok && return 0; P=$(port_pid $1); [ -z "$P" ] && [ $i -gt 20 ] && return 1; sleep 3; done; return 1; }
smoke(){ R=$(curl -s -m 300 localhost:$1/v1/chat/completions -H 'Content-Type: application/json' -d '{"messages":[{"role":"user","content":"Answer with one word: positive, negative or neutral. A flood destroyed 200 homes."}],"temperature":0,"max_tokens":5,"chat_template_kwargs":{"enable_thinking":false}}' | grep -o '"content":"[^"]*"' | head -1); [ -n "$R" ] && { log "smoke $1: $R"; return 0; }; log "smoke $1 FAILED"; return 1; }
START=$(date '+%F %T'); T0=$(date +%s)
restore(){
  trap - EXIT TERM INT
  for p in $(pgrep -f "ctx31[.]py run") $(pgrep -f "story_index_ctx[.]py"); do kill $p; done
  servers_down 11490
  (cd $APP && ./run_all.sh start >> $LOG 2>&1)
  log "restored: $(cd $APP && ./run_all.sh status 2>/dev/null | grep -cE ' up ') up"
  (cd $BK && ./start_story_engine.sh >> $LOG 2>&1)
  for i in $(seq 1 40); do curl -s -m 5 localhost:5014/api/health | grep -q reranker && break; sleep 5; done
  log "live :5014: $(curl -s -m 5 localhost:5014/api/health | $PYS -c 'import json,sys; d=json.load(sys.stdin); print(d["stories"], "stories,", d["reranker"], "|", d["coverage"][-120:])' 2>&1)"
  if [ $LIVE = 1 ]; then
    for i in $(seq 1 120); do
      curl -s -m 10 localhost:5014/api/story_alerts/state | $PYS -c 'import json,sys; d=json.load(sys.stdin); sys.exit(0 if d.get("busy") is None and d["keywords"] and all(k["checked"] >= d["released"] for k in d["keywords"]) else 1)' 2>/dev/null && break; sleep 5; done
    log "alerts swept: $(curl -s -m 10 localhost:5014/api/story_alerts/state | $PYS -c 'import json,sys; d=json.load(sys.stdin); print([(k["text"], k["total"]) for k in d["keywords"]], d.get("error"))' 2>&1)"
    (cd $W && $PYS alerts13.py carry $NEWDB $NEWIX >> $LOG 2>&1); log "alerts carry exit $?"
  fi
  sleep 60
  IDS=$(cd $APP && $PYH -c "import db, json; print(json.dumps([r['id'] for r in db.query(\"SELECT id FROM slots WHERE status='error' AND updated_at >= '$START'\")]))")
  if [ "$IDS" != "[]" ]; then log "requeue $IDS: $(curl -s -m 60 -X POST localhost:5003/api/dash/jobs/requeue-failed -H 'Content-Type: application/json' -d "{\"slot_ids\": $IDS}" | cut -c1-120)"
  else log "no slot failed during the stop"; fi
  log "GPUs after restore: $(gpus); window $(( ($(date +%s) - T0) / 60 )) min; went live: $LIVE"
}
[ -s $G31 ] && [ ! -e $NEWIX ] && [ ! -e $NEWDB ] && [ -x $BK/start_story_engine.sh.31bctx ] || { log "inputs missing or outputs already exist -- nothing stopped"; exit 1; }
trap restore EXIT; trap 'log "stopped by signal"; exit 1' TERM INT
log "start; GPU apps: $(gpu_apps); GPUs $(gpus)"
P=$(port_pid 5014); [ -n "$P" ] && { kill $P; log "story engine $P stopped"; }
log "stopping all services"; (cd $APP && ./run_all.sh stop >> $LOG 2>&1)
for i in $(seq 1 100); do [ -z "$(gpu_apps)" ] && break; sleep 3; done
[ -n "$(gpu_apps)" ] && { log "GPU still busy after stop: $(gpu_apps) -- abort"; exit 1; }
log "GPUs free: $(gpus)"

# ---- 1: Gemma 4 31B over both GPUs (np16/32768 = same KV size as the np4/32768 that ran on 11-26)
NP=0
for cfg in "16 32768" "8 16384" "4 16384"; do
  set -- $cfg
  (setsid $C/serve.sh 0,1 11490 $G31 $1 $2 -ctk q8_0 -ctv q8_0 -ub 256 --kv-unified > $W/logs/llama_31b_ctx_np$1.log 2>&1 < /dev/null &)
  if up 11490 150 && smoke 11490; then NP=$1; break; fi
  log "31B np$1 ctx $2 did not come up: $(grep -iE 'error|fail|out of memory' $W/logs/llama_31b_ctx_np$1.log | tail -1 | cut -c1-200)"; servers_down 11490
done
[ $NP = 0 ] && { log "31B did not come up -- abort"; exit 1; }
log "31B up np$NP; GPUs $(gpus)"; t=$(date +%s)
(cd $W && timeout 14400 $PYS ctx31.py run 11490 $(( NP * 2 )) >> $W/logs/ctx31.log 2>&1)
log "ctx31 exit $? in $(( $(date +%s) - t )) s: $(tail -1 $W/logs/ctx31.log | cut -c1-300)"
servers_down 11490

# ---- 2: index (unchanged passages reuse their vectors; new = 31B news with a context line), GPU 0
t=$(date +%s)
(cd $BK && CUDA_VISIBLE_DEVICES=0 PYTHONUTF8=1 HF_HUB_OFFLINE=1 STORY_DIR=$W/s14/live31b STORY_CTX_DIRS=ctx,ctx31 STORY_INDEX_DIR=$NEWIX \
   STORY_REUSE_INDEX=$BK/clips_nov14/stories/index_ctx_31b timeout 2400 $PYS story_index_ctx.py > $W/logs/index13.log 2>&1)
log "index exit $? in $(( $(date +%s) - t )) s: $(grep -E 'stories,|reused|built' $W/logs/index13.log | tr '\n' ' ' | cut -c1-250)"

# ---- 3: gate, then go live
if (cd $W && $PYS verify13.py $NEWIX >> $LOG 2>&1); then
  (cd $W && $PYS alerts13.py make $NEWDB >> $LOG 2>&1) && cp -p $BK/start_story_engine.sh $BK/start_story_engine.sh.bak_before_31bctx_2026-11-27 \
    && cp $BK/start_story_engine.sh.31bctx $BK/start_story_engine.sh && LIVE=1
  log "gate passed; launcher -> index_ctx_31b_ctx: $LIVE"
else log "GATE FAILED -- :5014 stays on index_ctx_31b"; fi
log "window end"
