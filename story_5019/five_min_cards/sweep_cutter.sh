#!/bin/bash
# Shortens e4b_sweep.sh: each layout stops once it has ~4 min of steady state (GPUs are compute-bound; more slots
# measured slower), so production is back sooner. Stopping a layout's cards_v7.py lets e4b_sweep.sh move on.
C=/home/mediaplanet/.cache/five_min_cards
for tag in e4b_1x32 e4b_1x64 e4b_2x32; do
  until ps -eo args | grep -q "[c]ards_v7.py .* $tag "; do sleep 3; done
  t0=$(date +%s)
  while ps -eo args | grep -q "[c]ards_v7.py .* $tag "; do
    n=$(wc -l < $C/cards_$tag.jsonl 2>/dev/null || echo 0)
    if [ $(( $(date +%s) - t0 )) -ge 330 ] && [ "$n" -ge 60 ] || [ "$n" -ge 100 ]; then
      ps -eo pid,args | awk -v t=" $tag " '/[c]ards_v7\.py/ && index($0, t) {print $1}' | xargs -r kill
      echo "$(date '+%F %T') $tag cut at $n cards (enough for its steady-state rate)" >> $C/logs/e4b_sweep.log; break
    fi
    sleep 10
  done
done
