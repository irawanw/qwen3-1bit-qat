#!/bin/bash
# v6 training: LOGIT-ONLY (no hidden distillation) + FLAT sustained LR 2e-4, on the
# 3x-bigger corpus (235k, teacher_cache_v6.npz). Rationale: the hidden-distill+cosine
# run crawled on sign-flips (7.3->7.7%) and deep layers wouldn't move; hidden-MSE to the
# FP16 teacher likely ANCHORED the weights near Qwen3, and the decaying LR settled them.
# This run removes both brakes to test whether weights finally travel toward Bonsai (13%).
# Constant LR via --lr == --min-lr. Resumes the current ckpt (step 186466). GPU2 ONLY.
#   Usage: ./run_train_v6.sh [seconds]   (default 43200 = 12h)
set -u
cd /home/green-gpu/bonsai-pilot
export CUDA_VISIBLE_DEVICES=2
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

DUR=${1:-43200}
CACHE=teacher_cache_v6.npz
LOG=full_train.log
PY=/usr/bin/python3
START=$(date +%s); END=$(( START + DUR ))
fails=0
log(){ echo "[supervisor $(date +%H:%M:%S)] $*" | tee -a "$LOG"; }

log "=== v6 logit-only FLAT-LR(2e-4) run; budget ${DUR}s; cache $CACHE ==="
while [ "$(date +%s)" -lt "$END" ]; do
  while [ "$(date +%s)" -lt "$END" ]; do
    free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | sed -n '3p')
    [ "${free:-0}" -ge 20000 ] && break
    log "GPU2 ${free}MiB free, waiting 60s"; sleep 60
  done
  [ "$(date +%s)" -ge "$END" ] && break
  remain=$(( END - $(date +%s) ))
  log "launching full_train logit-only flat-LR (${remain}s left, fails=$fails)"
  $PY full_train.py --resume --cache "$CACHE" --bs 1 --grad-accum 16 \
     --lr 2e-4 --min-lr 2e-4 --warmup-steps 1000 --sched-start 186466 --sched-total 999999999 \
     --max-steps 999999999 --save-every 250 --log-every 50 --gen-every 1000 >> "$LOG" 2>&1 &
  PID=$!; echo "$PID" > full_train.pid
  while kill -0 "$PID" 2>/dev/null; do
    if [ "$(date +%s)" -ge "$END" ]; then
      log "budget reached -> SIGTERM $PID (checkpoint+exit)"; kill -TERM "$PID"; wait "$PID"
      log "=== DONE: clean stop after ${DUR}s ==="; exit 0
    fi
    sleep 10
  done
  wait "$PID"; code=$?
  [ "$(date +%s)" -ge "$END" ] && break
  fails=$(( fails + 1 )); log "full_train exited (code $code, fail #$fails); resuming in 30s"
  if [ "$fails" -ge 20 ]; then log "too many failures -> abort"; exit 1; fi
  sleep 30
done
log "=== window ended ==="
