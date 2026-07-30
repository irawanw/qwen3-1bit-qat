#!/bin/bash
# Supervised 6h teacher self-distillation run (corpus_v5). Crash-proof, same
# pattern as run_12h.sh: auto-resumes from selfdistill_progress.txt if it dies,
# waits out GPU-2 contention, stops cleanly at the time budget.
# Usage: ./selfdistill_6h.sh [seconds]   (default 21600 = 6h).  GPU 2 ONLY.
set -u
cd /home/green-gpu/bonsai-pilot
export CUDA_VISIBLE_DEVICES=2
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

DUR=${1:-21600}
LOG=selfdistill.log
PY=/usr/bin/python3
START=$(date +%s); END=$(( START + DUR ))
fails=0

log(){ echo "[supervisor $(date +%H:%M:%S)] $*" | tee -a "$LOG"; }

log "=== 6h self-distillation run start; budget ${DUR}s ==="
while [ "$(date +%s)" -lt "$END" ]; do
  while [ "$(date +%s)" -lt "$END" ]; do
    free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | sed -n '3p')
    [ "${free:-0}" -ge 18000 ] && break
    log "GPU2 only ${free}MiB free (renter?), waiting 60s"; sleep 60
  done
  [ "$(date +%s)" -ge "$END" ] && break

  remain=$(( END - $(date +%s) ))
  log "launching teacher_selfdistill (${remain}s left, fails=$fails)"
  $PY teacher_selfdistill.py --budget-sec "$remain" >> "$LOG" 2>&1 &
  PID=$!; echo "$PID" > selfdistill.pid

  while kill -0 "$PID" 2>/dev/null; do
    if [ "$(date +%s)" -ge "$END" ]; then
      log "time budget reached -> SIGTERM $PID"
      kill -TERM "$PID"; wait "$PID"
      log "=== DONE: clean stop after ${DUR}s ==="; exit 0
    fi
    sleep 10
  done
  wait "$PID"; code=$?
  [ "$(date +%s)" -ge "$END" ] && break
  if [ "$code" -eq 0 ]; then
    log "teacher_selfdistill finished (prompt pool exhausted) -> done early"
    exit 0
  fi
  fails=$(( fails + 1 ))
  log "teacher_selfdistill exited (code $code, fail #$fails); resuming in 30s"
  if [ "$fails" -ge 20 ]; then log "too many failures -> abort"; exit 1; fi
  sleep 30
done
log "=== window ended ==="
