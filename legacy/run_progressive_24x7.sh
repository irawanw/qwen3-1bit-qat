#!/bin/bash
# Progressive ternary QAT run targeting 50% retention.
# Keeps all artifacts separate from the hard-ternary v6 baseline.
set -u
cd /home/green-gpu/bonsai-pilot
export CUDA_VISIBLE_DEVICES=2
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

PY=/usr/bin/python3
DUR=${1:-86400}
START=$(date +%s)
END=$(( START + DUR ))
LOG=progressive_train_v2.log
CKPT=progressive_train_v2.ckpt
CACHE=teacher_cache_v6_npy
fails=0

log(){ echo "[progressive-supervisor $(date +%Y-%m-%d_%H:%M:%S)] $*" | tee -a "$LOG"; }

log "=== target retention 50%; cache=$CACHE ckpt=$CKPT duration=${DUR}s ==="
while [ "$(date +%s)" -lt "$END" ]; do
  remain=$(( END - $(date +%s) ))
  log "launching progressive training (${remain}s left, fails=$fails)"
  $PY -u full_train_progressive.py --resume --model /home/green-gpu/bonsai-pilot/models/qwen3-orig \
    --cache "$CACHE" --ckpt "$CKPT" \
    --bs 1 --grad-accum 1 \
    --lr 2e-5 --min-lr 2e-5 --warmup-steps 100 \
    --max-train-len 256 \
    --progressive-tokens 500000000 --target-retention 0.50 \
    --kl-w 0.5 --lm-w 1.0 --weight-decay 0.0 \
    --max-steps 999999999 --save-every 250 --log-every 10 --gen-every 1000 >> "$LOG" 2>&1 &
  PID=$!
  echo "$PID" > progressive_train.pid

  while kill -0 "$PID" 2>/dev/null; do
    if [ "$(date +%s)" -ge "$END" ]; then
      log "budget reached -> SIGTERM $PID (checkpoint+exit)"
      kill -TERM "$PID"
      wait "$PID"
      log "collecting final diagnostics"
      $PY zerofrac.py "$CKPT" >> progressive_diagnostics.log 2>&1
      $PY signflip_vs_bonsai.py "$CKPT" >> progressive_diagnostics.log 2>&1
      log "=== DONE: clean stop after ${DUR}s ==="
      exit 0
    fi
    sleep 10
  done

  wait "$PID"
  code=$?
  [ "$(date +%s)" -ge "$END" ] && break
  fails=$(( fails + 1 ))
  log "progressive training exited (code $code, fail #$fails); running diagnostics then resuming"
  $PY zerofrac.py "$CKPT" >> progressive_diagnostics.log 2>&1 || true
  $PY signflip_vs_bonsai.py "$CKPT" >> progressive_diagnostics.log 2>&1 || true
  if [ "$fails" -ge 20 ]; then
    log "too many failures -> abort"
    exit 1
  fi
  sleep 30
done

log "=== window ended ==="
