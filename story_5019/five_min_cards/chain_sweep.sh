#!/bin/bash
# When bench_v7d.sh has finished Qwen3.5-9B, stop it before its restore and start e4b_sweep.sh (which restores at the end).
C=/home/mediaplanet/.cache/five_min_cards
until grep -q "v7_q35_9b done in" $C/logs/bench_v7d.log; do sleep 2; done
kill -9 $(ps -eo pid,args | awk '/[b]ench_v7d\.sh/ {print $1}') 2>/dev/null
for p in $(ps -eo pid,args | awk '/[l]lama-server -m/ {print $1}'); do kill $p; done
sleep 8
echo "$(date '+%F %T') Qwen3.5-9B done; restore deferred to e4b_sweep.sh (user: run E4B with as many parallel instances as possible)" >> $C/logs/bench_v7d.log
cd $C && setsid nohup ./e4b_sweep.sh > $C/logs/e4b_sweep.out 2>&1 < /dev/null &
