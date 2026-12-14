#!/bin/bash
# Start the :5014 story engine behind the :5019 test page with the LIVE settings (2026-11-23, user: "go ahead switch
# 5019 to mxbai-large + word fix" + "show first results as soon as they arrive"). Stops a running :5014 first.
# 2026-11-27 (user: "make 5019 live with 31B stories"): index_ctx_31b = Indian channels 8-9 AM, 1-2 PM, 7-8 PM split by Gemma 4
# 31B on the regional text (no context lines, no tone); all other stories unchanged from index_ctx. Own alerts DB.
# ROLLBACK: cp start_story_engine.sh.bak_before_31b_2026-11-27 start_story_engine.sh; setsid ./start_story_engine.sh
# 2026-11-27 window13 (user: "do these all using gemma 31B"): index_ctx_31b_ctx = the same stories + Gemma 4 31B tone,
# category and context line on the 31B news stories; alerts DB story_alerts_31b_ctx.sqlite.
# ROLLBACK to the 31B mix without lines: cp start_story_engine.sh.bak_before_31bctx_2026-11-27 start_story_engine.sh; setsid ./start_story_engine.sh
# 2026-11-28 (user: "yes build it on 5019, also fix the repeat loop"): index_ctx_31b_ctx_fix15 = the same stories with the 79
# looped Sarvam translations re-translated (wtpsplit_test/retrans15.py, Sarvam + DRY) + parts.json (each story's 30-s
# chunks with their time); STORY_PARTS=1 -> rows show only the parts that say the words, each with its time. Same alerts DB.
# ROLLBACK: cp start_story_engine.sh.bak_before_fix15_2026-11-28 start_story_engine.sh; setsid ./start_story_engine.sh
#   setsid ./start_story_engine.sh        (log: logs/story_engine.log)
B=/home/mediaplanet/.cache/translate_bakeoff
P=$(ss -ltnp | grep ":5014 " | grep -o "pid=[0-9]*" | cut -d= -f2 | head -1); [ -n "$P" ] && { kill $P; sleep 5; }
cd $B
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 HF_HUB_OFFLINE=1 PYTHONUTF8=1 STORY_ENGINE_PORT=5014 \
  STORY_INDEX_DIR=$B/clips_nov14/stories/index_ctx_31b_ctx_fix15 STORY_PARTS=1 STORY_ALERT_DB=$B/story_alerts_31b_ctx.sqlite STORY_QCLEAN=1 STORY_WORDNET=1 \
  STORY_RERANKER=mxbai_large STORY_WORD_FORMS=1 STORY_WORD_PLURAL=1 STORY_WORD_GATE=1 STORY_FIRST_BLOCK=32 STORY_PUBLISH_EVERY=64 \
  STORY_COVERAGE="14 Nov 2026 8-10 AM, 1-2 PM, 6-8 PM, 39 channels, 5-min clips: Sarvam English stories; Indian channels 8-9 AM, 1-2 PM, 7-8 PM split by Gemma 4 31B on the regional text + 31B context lines and tone, the rest split by Gemma 4 12B + 12B context lines; looped translations re-translated" \
  setsid nohup /home/mediaplanet/.pyenv/versions/intelli_search/bin/python story_engine.py > $B/logs/story_engine.log 2>&1 < /dev/null &
for i in $(seq 1 60); do curl -s -m 3 localhost:5014/api/health | grep -q '"ok"' && break; sleep 3; done
curl -s -m 3 localhost:5014/api/health | grep -q '"ok"' && echo "story engine up on :5014" || echo "story engine NOT up -- see $B/logs/story_engine.log"
