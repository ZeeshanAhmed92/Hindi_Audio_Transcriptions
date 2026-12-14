#!/bin/bash
# PLAN12 phase 5: kill ONLY the :5064 engine copy if MemAvailable < 2 GB (never production / live :5014 / VS Code).
# Every 2 s; exits after 10 min with no copy running.
L=/home/mediaplanet/.cache/wtpsplit_test/logs/ram_guard12.log; idle=0
while [ $idle -lt 300 ]; do
  P=$(ss -ltnp | grep ":5064 " | grep -o "pid=[0-9]*" | cut -d= -f2 | head -1)
  if [ -z "$P" ]; then idle=$((idle+1)); else idle=0; fi
  avail=$(awk '/MemAvailable/{print $2}' /proc/meminfo)
  if [ -n "$P" ] && [ "$avail" -lt 2000000 ]; then echo "$(date '+%F %T') MemAvailable ${avail} kB < 2 GB: killing $P" >> $L; kill -9 $P; fi
  sleep 2
done
echo "$(date '+%F %T') guard exit" >> $L
