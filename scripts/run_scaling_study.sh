#!/usr/bin/env bash
# Scaling study: does quality improve predictably with compute?
#
# The goal is NOT to produce a maximal 1.7B model. It is to show whether this recipe
# scales -- if quality tracks budget with a healthy exponent, whoever has more hardware
# (or a 27B backbone) can extrapolate; if it plateaus, that saves them the attempt.
#
# Four points on ONE corpus and ONE config, spanning 8x:
#     6h  ~21M tokens
#    12h  ~42M   <- already covered by the 40M run (11.4h); not repeated
#    24h  ~84M
#    48h  ~168M
# Each gets the same full evaluation.
#
# Everything is resumable: each budget writes its own checkpoint, and a failed eval does
# not stop the chain. Snapshots are OFF -- at ~7 GB each they would exhaust the disk over
# a 3-day run, and the rolling checkpoint is enough to resume.
set -u
cd /home/green-gpu/bonsai-pilot
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export CUDA_VISIBLE_DEVICES=3
RATE=970                    # measured tok/s for this exact config
TPS=2162                    # measured tokens per step
say() { echo "[$(date '+%m-%d %H:%M:%S')] $*"; }

train_one() {   # $1 = hours
  local H="$1"
  local LABEL="t${H}h"
  local TOK=$(( H * 3600 * RATE ))
  local STEPS=$(( TOK / TPS ))
  local CKPT="/home/green-gpu/bonsai-pilot/ckpt/binary_${LABEL}.ckpt"

  if grep -q "STOPPED at step" "logs/binary_${LABEL}.log" 2>/dev/null; then
    say "$LABEL already finished -- skipping training"
  else
    say "TRAIN $LABEL : ${TOK} tokens, ${STEPS} steps, ~${H}h"
    df -h /home | tail -1
    python3 full_train_progressive.py \
      --quant binary --cache teacher_cache_v6_npy teacher_cache_v6b_npy \
      --exclude-idx artifacts/slq_bridge_20260726_094500/splits/train_exclude_idx.npy \
      --ramp logt --phases 20 --hard-frac 0.15 --progressive-tokens "$TOK" \
      --grad-checkpointing --paged-optimizer --dev cuda:0 \
      --ckpt "$CKPT" --resume \
      --max-steps "$STEPS" --bs 8 --max-train-len 384 \
      --lr 1e-5 --min-lr 5e-6 --warmup-steps 300 --sched-start 0 --sched-total "$STEPS" \
      --log-every 100 --save-every 500 --snapshot-every 0 --gen-every 100000000 \
      >> "logs/binary_${LABEL}.log" 2>&1 || say "  TRAIN $LABEL exited nonzero"
  fi

  say "EVAL $LABEL"
  bash scripts/run_eval.sh "$LABEL" "$CKPT" 250 300 || say "  eval $LABEL failed"
  # keep the checkpoint: it is the only way to re-evaluate this point later
  say "$LABEL done | disk: $(df -h /home | tail -1 | awk '{print $4}') free"
}

say "SCALING STUDY START"
for H in 6 24 48; do
  train_one "$H"
done

say "building the curve"
python3 -m slq_bridge.scaling_summary || say "  summary failed"
say "SCALING STUDY COMPLETE"
