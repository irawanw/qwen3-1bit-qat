#!/bin/bash
# Supervised long run for the ternary QAT student. Crash-proof:
#  - auto-resumes full_train.py from its last checkpoint if it ever dies
#  - waits out GPU-2 contention (renter) instead of crash-looping
#  - stops cleanly at the time budget (default 12h), letting the trainer checkpoint
# Usage: ./run_12h.sh [seconds]   (default 43200 = 12h).  GPU 2 ONLY.
set -u
cd /home/green-gpu/bonsai-pilot
export CUDA_VISIBLE_DEVICES=2
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True   # avoid fragmentation OOM over 12h

DUR=${1:-43200}
CACHE=teacher_cache_v4.npz
LOG=full_train.log
PY=/usr/bin/python3
START=$(date +%s); END=$(( START + DUR ))
fails=0

log(){ echo "[supervisor $(date +%H:%M:%S)] $*" | tee -a "$LOG"; }

log "=== 12h supervised run start; budget ${DUR}s; cache $CACHE ==="
while [ "$(date +%s)" -lt "$END" ]; do
  # wait for GPU2 to have room before (re)launching (renter safety)
  while [ "$(date +%s)" -lt "$END" ]; do
    free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | sed -n '3p')
    [ "${free:-0}" -ge 20000 ] && break
    log "GPU2 only ${free}MiB free (renter?), waiting 60s"; sleep 60
  done
  [ "$(date +%s)" -ge "$END" ] && break

  remain=$(( END - $(date +%s) ))
  log "launching full_train (${remain}s left, fails=$fails)"
  $PY full_train.py --resume --cache "$CACHE" \
      --max-steps 100000000 --save-every 250 --log-every 50 --gen-every 1000 >> "$LOG" 2>&1 &
  PID=$!; echo "$PID" > full_train.pid

  # supervise: stop at END (clean SIGTERM->checkpoint), else detect a crash
  while kill -0 "$PID" 2>/dev/null; do
    if [ "$(date +%s)" -ge "$END" ]; then
      log "time budget reached -> SIGTERM $PID (checkpoint+exit)"
      kill -TERM "$PID"; wait "$PID"
      log "=== DONE: clean stop after ${DUR}s ==="; exit 0
    fi
    sleep 10
  done
  wait "$PID"; code=$?
  [ "$(date +%s)" -ge "$END" ] && break
  fails=$(( fails + 1 ))
  log "full_train exited (code $code, fail #$fails); resuming in 30s"
  if [ "$fails" -ge 20 ]; then log "too many failures -> abort"; exit 1; fi
  sleep 30
done
log "=== window ended ==="
