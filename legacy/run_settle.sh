#!/bin/bash
# Settle-recipe experiment (evidence-based fix): hidden-state distillation + cosine LR
# decay + weight-decay sparsity pressure, from the pre-scatter 27312 plateau ckpt.
# Goal: reproduce Bonsai's prune-and-settle (zeros 31%->~40%) instead of v6 scatter.
# GPU2 only. Crash-proof (resumes), wall-clock budget then graceful SIGTERM.
# Usage: bash run_settle.sh [BUDGET_SECONDS]   (default 10800 = 3h)
set -u
cd /home/green-gpu/bonsai-pilot
export CUDA_VISIBLE_DEVICES=2
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=/usr/bin/python3
BUDGET="${1:-10800}"
START=$(date +%s)
LOG=full_train_settle.log

launch(){
  setsid $PY full_train.py --resume --ckpt full_train_settle.ckpt \
    --cache teacher_cache_v5h.npz --hidden-prefix teacher_hidden_v5 --hidden-w 1.0 \
    --bs 1 --grad-accum 16 \
    --lr 1e-4 --min-lr 1e-6 --warmup-steps 200 --sched-start 27312 --sched-total 77312 \
    --weight-decay 0.5 \
    --max-steps 999999999 --save-every 250 --log-every 50 --gen-every 1000 >> "$LOG" 2>&1 &
  echo $!
}

echo "[settle $(date +%H:%M:%S)] launching trainer (budget ${BUDGET}s)" | tee -a "$LOG"
PID=$(launch); echo "[settle] trainer PID $PID" | tee -a "$LOG"

# live sparsity/scatter trajectory logger (CPU, off the training GPU) every ~15 min
( while kill -0 "$PID" 2>/dev/null; do
    sleep 900
    Z=$(CUDA_VISIBLE_DEVICES="" /usr/bin/python3 zerofrac.py full_train_settle.ckpt 2>/dev/null)
    echo "[sparsity $(date +%H:%M:%S)] $Z" >> settle_trajectory.log
  done ) &
while :; do
  ELAPSED=$(( $(date +%s) - START ))
  if [ "$ELAPSED" -ge "$BUDGET" ]; then
    echo "[settle $(date +%H:%M:%S)] budget hit (${ELAPSED}s) -> SIGTERM $PID (graceful save)" | tee -a "$LOG"
    kill -TERM "$PID" 2>/dev/null
    break
  fi
  if ! kill -0 "$PID" 2>/dev/null; then
    echo "[settle $(date +%H:%M:%S)] trainer died early -> resume" | tee -a "$LOG"
    sleep 5; PID=$(launch); echo "[settle] relaunched PID $PID" | tee -a "$LOG"
  fi
  sleep 20
done
for i in $(seq 1 40); do kill -0 "$PID" 2>/dev/null || break; sleep 3; done
echo "[settle $(date +%H:%M:%S)] trainer stopped" | tee -a "$LOG"
