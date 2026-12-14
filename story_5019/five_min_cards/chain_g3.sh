#!/bin/bash
# Starts the Gemma 3 4B v12 test once the field test (GPU 1) has finished and the GGUF is downloaded, so the card timing
# is not shared with another GPU job.
C=/home/mediaplanet/.cache/five_min_cards
until [ -f $C/models/gemma3_4b/gemma-3-4b-it-qat-Q4_0.gguf ] && ! ps -eo args | grep -q "[f]ields_test.py"; do sleep 15; done
cd $C && setsid nohup ./v12g3_test.sh > $C/logs/v12g3_test.out 2>&1 < /dev/null &
