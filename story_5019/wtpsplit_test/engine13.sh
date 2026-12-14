#!/bin/bash
# Story engine COPY (same code, same env as start_story_engine.sh) on :5064, GPU 1, index dir $1, alerts DB in the
# scratchpad (never the demo DBs). For the polled re-measure 2026-11-27.   setsid ./engine13.sh <index dir>
B=/home/mediaplanet/.cache/translate_bakeoff; W=/home/mediaplanet/.cache/wtpsplit_test
P=$(ss -ltnp | grep ":5064 " | grep -o "pid=[0-9]*" | cut -d= -f2 | head -1); [ -n "$P" ] && { kill $P; sleep 5; }
cd $B
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 HF_HUB_OFFLINE=1 PYTHONUTF8=1 STORY_ENGINE_PORT=5064 \
  STORY_INDEX_DIR=$1 STORY_ALERT_DB=/tmp/claude-1000/-home-mediaplanet-Projects-Hindi-Audio-Transcriptions/b886b9ea-5cbf-4f5a-921f-7d857eb36147/scratchpad/alerts_copy_$(basename $1).sqlite \
  STORY_QCLEAN=1 STORY_WORDNET=1 STORY_RERANKER=mxbai_large STORY_WORD_FORMS=1 STORY_WORD_PLURAL=1 STORY_WORD_GATE=1 \
  STORY_FIRST_BLOCK=32 STORY_PUBLISH_EVERY=64 STORY_COVERAGE="test copy $(basename $1)" \
  setsid nohup /home/mediaplanet/.pyenv/versions/intelli_search/bin/python story_engine.py > $W/logs/engine13_$(basename $1).log 2>&1 < /dev/null &
for i in $(seq 1 80); do curl -s -m 3 localhost:5064/api/health | grep -q '"ok"' && break; sleep 3; done
curl -s -m 3 localhost:5064/api/health | grep -q '"ok"' && echo "engine copy up on :5064 ($1)" || echo "engine copy NOT up -- see $W/logs/engine13_$(basename $1).log"
