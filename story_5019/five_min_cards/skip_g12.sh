#!/bin/bash
# User 2026-11-02 18:00: "continue gemma e4b, qwen 3-4b and dhee" (Gemma 12B later on request): when bench_v7.sh has
# finished E4B, stop it before Gemma 12B and start bench_v7b.sh (Qwen3-4B, then Dhee if converted, then restore).
C=/home/mediaplanet/.cache/five_min_cards; L=$C/logs/bench_v7.log
until grep -q "v7_e4b done in" $L; do sleep 10; done
kill -9 $(ps -eo pid,args | awk '/[b]ench_v7\.sh/ {print $1}') 2>/dev/null
sleep 1
for p in $(ps -eo pid,args | awk '/[c]ards_v7\.py/ {print $1}'); do kill $p; done
for p in $(ps -eo pid,args | awk '/[l]lama-server -m/ {print $1}'); do kill $p; done
for i in $(seq 1 30); do [ -z "$(nvidia-smi --query-compute-apps=pid,process_name --format=csv,noheader | grep -vE 'soffice|rustdesk')" ] && break; sleep 2; done
echo "$(date '+%F %T') E4B done; Gemma 12B skipped (user); handing over to bench_v7b.sh" >> $L
cd $C && setsid nohup ./bench_v7b.sh > $C/logs/bench_v7b.out 2>&1 < /dev/null &
