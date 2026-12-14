#!/bin/bash
# PLAN16 GPU window (user 2026-11-30: "yes do test 1 and test 2 both, stop the production and fast the process").
# All services + :5014 stopped; GPU 1: IndicSBERT encode (English sentences + questions); GPU 0: story engine COPY on :5064
# (live launcher settings, scratch alerts DB) -> live rows of the 30 questions; then twins (CPU) and the extra-net rerank
# (mxbai-large, GPU 1). EXIT trap: copy stopped, production back (run_all.sh start, :5014 via start_story_engine.sh),
# failed slots since the stop requeued.   Launch: setsid ./win16.sh   Stop early: kill $(cat logs/win16.pid)
S=/home/mediaplanet/.cache/story_bnd/isb16; BK=/home/mediaplanet/.cache/translate_bakeoff
APP=/home/mediaplanet/Projects/Hindi_Audio_Transcriptions; SCR=/tmp/claude-1000/-home-mediaplanet-Projects-Hindi-Audio-Transcriptions/b886b9ea-5cbf-4f5a-921f-7d857eb36147/scratchpad
PYS=/home/mediaplanet/.pyenv/versions/intelli_search/bin/python; PYH=/home/mediaplanet/.pyenv/versions/hindi_transcription/bin/python
mkdir -p $S/logs; LOG=$S/logs/win16.log; echo $$ > $S/logs/win16.pid; cd $S
export CUDA_DEVICE_ORDER=PCI_BUS_ID HF_HUB_OFFLINE=1 PYTHONUTF8=1
log(){ echo "$(date '+%F %T') [w16] $*" >> $LOG; }
gpus(){ nvidia-smi --query-gpu=index,memory.used --format=csv,noheader | paste -sd' '; }
gpu_apps(){ nvidia-smi --query-compute-apps=pid,process_name --format=csv,noheader | grep -vE "soffice|rustdesk" | awk -F, '{print $1}' | paste -sd' '; }
port_pid(){ ss -ltnp | grep ":$1 " | grep -o "pid=[0-9]*" | cut -d= -f2 | head -1; }
START=$(date '+%F %T')
restore(){
  trap - EXIT TERM INT
  for p in $(pgrep -f "t16[.]py"); do kill $p; done
  P=$(port_pid 5064); [ -n "$P" ] && kill $P; sleep 5
  echo "{\"stage\": \"production_down\", \"wall_s\": $(( $(date +%s) - $(date -d "$START" +%s) )), \"start\": \"$START\", \"end\": \"$(date '+%F %T')\"}" >> $S/timing16.jsonl
  (cd $APP && ./run_all.sh start >> $LOG 2>&1)
  log "restored: $(cd $APP && ./run_all.sh status 2>/dev/null | grep -cE ' up ') up"
  (cd $BK && ./start_story_engine.sh >> $LOG 2>&1)
  for i in $(seq 1 60); do curl -s -m 5 localhost:5014/api/health | grep -q reranker && break; sleep 5; done
  log "live :5014: $(curl -s -m 5 localhost:5014/api/health | $PYS -c 'import json,sys; d=json.load(sys.stdin); print(d["stories"], "stories, parts", d.get("parts"), "|", d["coverage"][:60])' 2>&1)"
  sleep 60
  IDS=$(cd $APP && $PYH -c "import db, json; print(json.dumps([r['id'] for r in db.query(\"SELECT id FROM slots WHERE status='error' AND updated_at >= '$START'\")]))")
  if [ "$IDS" != "[]" ]; then log "requeue $IDS: $(curl -s -m 60 -X POST localhost:5003/api/dash/jobs/requeue-failed -H 'Content-Type: application/json' -d "{\"slot_ids\": $IDS}" | cut -c1-120)"
  else log "no slot failed during the stop"; fi
  log "GPUs after restore: $(gpus); production was down $(( ($(date +%s) - $(date -d "$START" +%s)) / 60 )) min"
}
trap restore EXIT; trap 'log "stopped by signal"; exit 1' TERM INT
log "start; GPU apps: $(gpu_apps); GPUs $(gpus)"
P=$(port_pid 5014); [ -n "$P" ] && { kill $P; log "story engine $P stopped"; }
log "stopping all services"; (cd $APP && ./run_all.sh stop >> $LOG 2>&1)
for i in $(seq 1 100); do [ -z "$(gpu_apps)" ] && break; sleep 3; done
[ -n "$(gpu_apps)" ] && { log "GPU still busy after stop: $(gpu_apps) -- abort"; exit 1; }

# engine copy on GPU 0 (same code + env as start_story_engine.sh, port 5064, scratch alerts DB)
(cd $BK && CUDA_VISIBLE_DEVICES=0 STORY_ENGINE_PORT=5064 STORY_INDEX_DIR=$BK/clips_nov14/stories/index_ctx_31b_ctx_fix15 STORY_PARTS=1 \
  STORY_ALERT_DB=$SCR/alerts_copy16.sqlite STORY_QCLEAN=1 STORY_WORDNET=1 STORY_RERANKER=mxbai_large STORY_WORD_FORMS=1 STORY_WORD_PLURAL=1 \
  STORY_WORD_GATE=1 STORY_FIRST_BLOCK=32 STORY_PUBLISH_EVERY=64 STORY_COVERAGE="PLAN16 test copy" \
  setsid nohup $PYS story_engine.py > $S/logs/engine16.log 2>&1 < /dev/null &)
# encode on GPU 1 meanwhile
t=$(date +%s); CUDA_VISIBLE_DEVICES=1 $PYS t16.py encode cuda >> $S/logs/t16.log 2>&1; log "encode exit $? in $(( $(date +%s) - t )) s: $(cat encode16.json 2>/dev/null)"
for i in $(seq 1 100); do curl -s -m 3 localhost:5064/api/health | grep -q '"ok"' && break; sleep 3; done
curl -s -m 3 localhost:5064/api/health | grep -q '"ok"' || { log "engine copy NOT up -- abort"; exit 1; }
log "engine copy up; GPUs $(gpus)"
t=$(date +%s); $PYS t16.py live 5064 >> $S/logs/t16.log 2>&1; log "live exit $? in $(( $(date +%s) - t )) s"
P=$(port_pid 5064); [ -n "$P" ] && kill $P
$PYS t16.py twins >> $S/logs/t16.log 2>&1; log "twins exit $?: $(tail -1 $S/logs/t16.log | cut -c1-160)"
t=$(date +%s); CUDA_VISIBLE_DEVICES=1 $PYS t16.py query cuda >> $S/logs/t16.log 2>&1; log "query exit $? in $(( $(date +%s) - t )) s: $(tail -1 $S/logs/t16.log | cut -c1-160)"
log "PLAN16 GPU part done"
