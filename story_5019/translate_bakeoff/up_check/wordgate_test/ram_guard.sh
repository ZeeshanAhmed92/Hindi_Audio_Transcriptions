#!/bin/bash
# Kill ONLY this test's jobs (story_engine_wg.py on :5064, diag.py) if MemAvailable < 2 GB, so the OOM killer never picks
# production or VS Code. Every 2 s; exits after 10 min with no test job.
L=/home/mediaplanet/.cache/translate_bakeoff/up_check/wordgate_test/ram_guard.log; idle=0
while [ $idle -lt 300 ]; do
  pids=$(pgrep -f "story_engine_wg[.]py|story_engine_pre[.]py|wordgate_test/diag[.]py|calib[.]py")
  if [ -z "$pids" ]; then idle=$((idle+1)); else idle=0; fi
  avail=$(awk '/MemAvailable/{print $2}' /proc/meminfo)
  if [ -n "$pids" ] && [ "$avail" -lt 2000000 ]; then
    echo "$(date '+%F %T') MemAvailable ${avail} kB < 2 GB: killing $pids" >> $L; kill -9 $pids
  fi
  sleep 2
done
echo "$(date '+%F %T') guard exit" >> $L
