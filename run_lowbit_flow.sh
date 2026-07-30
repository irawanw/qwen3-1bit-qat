#!/usr/bin/env bash
set -euo pipefail

ROOT="/home/green-gpu/bonsai-pilot"
GPU="${GPU:-2}"
MODEL="$ROOT/models/qwen3-orig"
CACHE="$ROOT/teacher_cache_v6_npy"
CKPT="$ROOT/bridge_binary_heal.ckpt"
LOG="$ROOT/lowbit_flow.log"

GSM8K_N="${GSM8K_N:-20}"
HE_N="${HE_N:-10}"
HEAL_STEPS="${HEAL_STEPS:-20000}"
BINARY_TOKENS="${BINARY_TOKENS:-50000000}"
CALIB_SEQS="${CALIB_SEQS:-128}"
CALIB_LEN="${CALIB_LEN:-128}"

cd "$ROOT"

{
  echo "=== lowbit flow start $(date -Is) ==="
  echo "gpu=$GPU model=$MODEL cache=$CACHE"
  echo "eval gsm8k=$GSM8K_N humaneval=$HE_N heal_steps=$HEAL_STEPS binary_tokens=$BINARY_TOKENS calib_seqs=$CALIB_SEQS calib_len=$CALIB_LEN"

  echo
  echo "=== stage 0: teacher eval ==="
  CUDA_VISIBLE_DEVICES="$GPU" python3 eval_lowbit_flow.py \
    --mode teacher --model "$MODEL" --dev cuda:0 --gsm8k "$GSM8K_N" --humaneval "$HE_N" \
    2>&1 | tee "$ROOT/lowbit_eval_teacher.log"

  echo
  echo "=== stage 1: calibrated mixed bridge eval ==="
  CUDA_VISIBLE_DEVICES="$GPU" python3 eval_lowbit_flow.py \
    --mode qmixcal --model "$MODEL" --cache "$CACHE" --dev cuda:0 \
    --calib-seqs "$CALIB_SEQS" --calib-len "$CALIB_LEN" \
    --gsm8k "$GSM8K_N" --humaneval "$HE_N" \
    2>&1 | tee "$ROOT/lowbit_eval_q3.log"

  echo
  echo "=== stage 2: 1-bit RTN eval ==="
  CUDA_VISIBLE_DEVICES="$GPU" python3 eval_lowbit_flow.py \
    --mode q1 --model "$MODEL" --dev cuda:0 --gsm8k "$GSM8K_N" --humaneval "$HE_N" \
    2>&1 | tee "$ROOT/lowbit_eval_q1.log"

  echo
  echo "=== stage 3: bridge->binary heal ==="
  CUDA_VISIBLE_DEVICES="$GPU" PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python3 train_bridge_binary.py \
    --model "$MODEL" --cache "$CACHE" --ckpt "$CKPT" --no-resume \
    --dev cuda:0 --bs 1 --grad-accum 1 --max-train-len 256 \
    --max-steps "$HEAL_STEPS" --binary-tokens "$BINARY_TOKENS" \
    --lr 2e-5 --min-lr 2e-6 --warmup-steps 200 \
    --kl-w 0.5 --lm-w 1.0 --log-every 25 --save-every 250 --gen-every 1000 \
    --calib-bridge --mixed-bridge --calib-seqs "$CALIB_SEQS" --calib-len "$CALIB_LEN" \
    2>&1 | tee "$ROOT/lowbit_heal.log"

  echo
  echo "=== stage 4: healed 1-bit eval ==="
  CUDA_VISIBLE_DEVICES="$GPU" python3 eval_lowbit_flow.py \
    --mode healed --model "$MODEL" --ckpt "$CKPT" --alpha 1.0 \
    --dev cuda:0 --gsm8k "$GSM8K_N" --humaneval "$HE_N" \
    2>&1 | tee "$ROOT/lowbit_eval_healed.log"

  echo "=== lowbit flow done $(date -Is) ==="
} 2>&1 | tee -a "$LOG"
