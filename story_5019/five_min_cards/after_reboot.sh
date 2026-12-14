#!/bin/bash
# Run once after the 2026-11-05 reboot (user chose "b": reboot to clear 4.3 GB of leaked VRAM on GPU 0 that made English
# ASR fail with CUDA out of memory). Production starts by itself (cron @reboot boot_start.sh); this script then:
#   1. waits for the dashboard (:5003) and English ASR (:5006),
#   2. requeues the 12 English slots that failed 17:00-17:01 (by id; the endpoint only takes slots still in 'error'),
#   3. starts the :5019 test page (now from ~/.cache/five_min_cards/ui_test -- /tmp is cleared at boot),
#   4. starts the :5014 card engine (engine_up_v13b.sh, today's settings).
C=/home/mediaplanet/.cache/five_min_cards; PYS=/home/mediaplanet/.pyenv/versions/intelli_search/bin/python
LOG=$C/logs/after_reboot.log; log(){ echo "$(date '+%F %T') $*" | tee -a $LOG; }
for p in 5003 5006; do
  for i in $(seq 1 120); do curl -s -m 3 localhost:$p/health >/dev/null 2>&1 && break; sleep 5; done
  log ":$p $(curl -s -m 3 localhost:$p/health >/dev/null 2>&1 && echo up || echo 'NOT up after 10 min')"
done
sleep 60       # let the English service finish loading before its slots come back
log "requeue: $(curl -s -m 60 -X POST localhost:5003/api/dash/jobs/requeue-failed -H 'Content-Type: application/json' \
    -d "{\"slot_ids\": $(cat $C/english_failed_2026-11-05.json)}" | cut -c1-200)"
(cd $C/ui_test && setsid nohup $PYS server.py > $C/logs/ui_5019.log 2>&1 < /dev/null &)
log ":5019 page started from $C/ui_test"
$C/engine_up_v13b.sh
for i in $(seq 1 60); do curl -s -m 3 localhost:5014/api/health | grep -q '"ok"' && break; sleep 5; done
log ":5014 card engine $(curl -s -m 3 localhost:5014/api/health | grep -q '"ok"' && echo up || echo 'NOT up')"
log "GPUs: $(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader | paste -sd' ')"
