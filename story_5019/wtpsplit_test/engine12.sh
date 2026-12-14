#!/bin/bash
# PLAN12 phase 5: story engine COPY of the live engine (same code file, same env as start_story_engine.sh) on :5064, GPU 0,
# with index $1 (old | new). Nothing live changes.   setsid ./engine12.sh <old|new>
B=/home/mediaplanet/.cache/translate_bakeoff; W=/home/mediaplanet/.cache/wtpsplit_test
case $1 in old) IX=$B/clips_nov14/stories/index;; new) IX=$W/s14/stories/index;; *) echo "old|new"; exit 1;; esac
P=$(ss -ltnp | grep ":5064 " | grep -o "pid=[0-9]*" | cut -d= -f2 | head -1); [ -n "$P" ] && { kill $P; sleep 5; }
cd $B
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 HF_HUB_OFFLINE=1 PYTHONUTF8=1 STORY_ENGINE_PORT=5064 \
  STORY_INDEX_DIR=$IX STORY_QCLEAN=1 STORY_WORDNET=1 \
  STORY_RERANKER=mxbai_large STORY_WORD_FORMS=1 STORY_WORD_PLURAL=1 STORY_WORD_GATE=1 STORY_FIRST_BLOCK=32 STORY_PUBLISH_EVERY=64 \
  STORY_COVERAGE="PLAN12 test copy ($1)" \
  setsid nohup /home/mediaplanet/.pyenv/versions/intelli_search/bin/python story_engine.py > $W/logs/engine12_$1.log 2>&1 < /dev/null &
for i in $(seq 1 80); do curl -s -m 3 localhost:5064/api/health | grep -q '"ok"' && break; sleep 3; done
curl -s -m 3 localhost:5064/api/health | grep -q '"ok"' && echo "engine copy up on :5064 ($1)" || echo "engine copy NOT up -- see $W/logs/engine12_$1.log"
