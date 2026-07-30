#!/bin/bash
# Disk safety net for the v6 cache+train run. Logs free space every 5 min; if NVMe
# free drops below 12GB, stops caching/training so a full disk can't corrupt writes.
cd /home/green-gpu/bonsai-pilot
while pgrep -f "cache_teacher.py|full_train.py|cache_then_train_v6.sh" >/dev/null; do
  free=$(df --output=avail -BG / | tail -1 | tr -dc '0-9')
  echo "[diskguard-v6 $(date +%H:%M:%S)] ${free}GB free" >> disk_guard.log
  if [ "${free:-999}" -lt 12 ]; then
    echo "[diskguard-v6 $(date +%H:%M:%S)] CRITICAL <12GB -> STOPPING" >> disk_guard.log
    pkill -f "cache_then_train_v6.sh"; pkill -f "run_train_v6.sh"
    pkill -TERM -f "cache_teacher.py"; pkill -TERM -f "full_train.py"
    break
  fi
  sleep 300
done
echo "[diskguard-v6 $(date +%H:%M:%S)] run ended; guard exiting" >> disk_guard.log
