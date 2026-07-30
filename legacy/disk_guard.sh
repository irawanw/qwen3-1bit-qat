#!/bin/bash
# Disk safety net for the unattended 12h generation. Logs free space every 5 min;
# if NVMe root free drops below 12GB, stops generation cleanly so a full disk can't
# corrupt a corpus write or crash the box. Exits on its own when generation ends.
cd /home/green-gpu/bonsai-pilot
while pgrep -f "teacher_selfdistill.py" >/dev/null; do
  free=$(df --output=avail -BG / | tail -1 | tr -dc '0-9')
  echo "[diskguard $(date +%H:%M:%S)] ${free}GB free on NVMe" >> disk_guard.log
  if [ "${free:-999}" -lt 12 ]; then
    echo "[diskguard $(date +%H:%M:%S)] CRITICAL <12GB free -> STOPPING generation" >> disk_guard.log
    pkill -f "selfdistill_6h.sh"
    pkill -TERM -f "teacher_selfdistill.py"
    break
  fi
  sleep 300
done
echo "[diskguard $(date +%H:%M:%S)] generation ended; guard exiting" >> disk_guard.log
