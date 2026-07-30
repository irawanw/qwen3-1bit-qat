#!/usr/bin/env bash
set -euo pipefail

ROOT="/home/green-gpu/bonsai-pilot"
GPU="${GPU:-2}"
MODEL="$ROOT/models/qwen3-orig"
CACHE="$ROOT/teacher_cache_v6_npy"
WAIT_PID_FILE="$ROOT/eval_alpha025_full.pid"
LOG="$ROOT/eval_compare_after_alpha025.log"

cd "$ROOT"

{
  echo "=== compare eval queue start $(date -Is) ==="
  if [[ -f "$WAIT_PID_FILE" ]]; then
    pid="$(cat "$WAIT_PID_FILE")"
    echo "waiting for alpha025 eval pid=$pid"
    while kill -0 "$pid" 2>/dev/null; do
      sleep 30
    done
  fi

  echo
  echo "=== base teacher full eval: GSM8K 200, HumanEval 40 ==="
  CUDA_VISIBLE_DEVICES="$GPU" python3 eval_lowbit_flow.py \
    --mode teacher --model "$MODEL" --dev cuda:0 \
    --gsm8k 200 --humaneval 40 \
    2>&1 | tee "$ROOT/eval_teacher_200_40.log"

  echo
  echo "=== qmixcal bridge full eval: GSM8K 200, HumanEval 40 ==="
  CUDA_VISIBLE_DEVICES="$GPU" python3 eval_lowbit_flow.py \
    --mode qmixcal --model "$MODEL" --cache "$CACHE" --dev cuda:0 \
    --calib-seqs 128 --calib-len 128 \
    --gsm8k 200 --humaneval 40 \
    2>&1 | tee "$ROOT/eval_qmixcal_200_40.log"

  echo "=== compare eval queue done $(date -Is) ==="
} 2>&1 | tee -a "$LOG"
