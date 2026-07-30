#!/bin/bash
# Hidden-state (feature) distillation run for the ternary Qwen3-1.7B student.
# The big change vs run_9h.sh: besides KL(top-K)+CE, we now add per-layer relative-MSE
# between the student's residual stream and the FP16 teacher's, read from the ragged
# int8 hidden cache on NVMe (teacher_hidden_v5.*). Plus warmup->cosine LR and grad-accum.
#
# Resumes from full_train.ckpt (the plateaued logit-only run @ step 27312) so we KEEP
# the already-good code/tools ability and add dense supervision for reasoning/chat.
# Schedule is anchored at --sched-start 27312 (fixed) so supervisor auto-resumes don't
# restart warmup. Runs until --max-steps (end of the first cosine cycle) or manual stop.
#
# Crash-proof: waits out GPU-2 contention, auto-resumes on death, Ctrl-C/SIGTERM in the
# trainer checkpoints cleanly. GPU 2 ONLY.
#   Usage: ./run_distill.sh
set -u
cd /home/green-gpu/bonsai-pilot
export CUDA_VISIBLE_DEVICES=2
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

CACHE=teacher_cache_v5h.npz          # NVMe: new logits (aligned with the hidden cache)
HPREFIX=teacher_hidden_v5            # NVMe: ragged int8 per-layer hidden states
LOG=full_train.log
PY=/usr/bin/python3

SCHED_START=27312                    # step of the plateaued ckpt we resume from
SCHED_TOTAL=562312                   # +535k steps ~= 150M tokens: first cosine cycle
fails=0

log(){ echo "[supervisor $(date +%H:%M:%S)] $*" | tee -a "$LOG"; }

log "=== hidden-distill run start; cache $CACHE + $HPREFIX ==="
while true; do
  while true; do
    free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | sed -n '3p')
    [ "${free:-0}" -ge 20000 ] && break
    log "GPU2 only ${free}MiB free (renter?), waiting 60s"; sleep 60
  done

  log "launching full_train (fails=$fails)"
  $PY full_train.py --resume --cache "$CACHE" --hidden-prefix "$HPREFIX" --hidden-w 1.0 \
      --bs 1 --grad-accum 16 --lr 1e-4 --min-lr 1e-5 --warmup-steps 1000 \
      --sched-start "$SCHED_START" --sched-total "$SCHED_TOTAL" --max-steps "$SCHED_TOTAL" \
      --save-every 250 --log-every 50 --gen-every 1000 >> "$LOG" 2>&1 &
  PID=$!; echo "$PID" > full_train.pid
  wait "$PID"; code=$?

  if [ "$code" -eq 0 ]; then
    log "=== DONE: full_train reached max-steps (end of cosine cycle) ==="; exit 0
  fi
  fails=$(( fails + 1 ))
  log "full_train exited (code $code, fail #$fails); resuming in 30s"
  if [ "$fails" -ge 20 ]; then log "too many failures -> abort"; exit 1; fi
  sleep 30
done
