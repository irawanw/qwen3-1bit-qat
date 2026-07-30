#!/usr/bin/env bash
# Full evaluation of one binary-QAT checkpoint.
#   run_eval.sh <label> <ckpt> [gsm8k_n] [arc_n]
#
# Three stages, in order of what they tell us:
#   1. distribution metrics on the frozen 5-domain split -- includes the per-domain
#      damage-repair comparison, which is a WITHIN-run contrast and so is not confounded
#      by budget. `general` had zero coverage in corpus_v5 and repaired only 39% in the
#      20M pilot versus 62-78% for the covered domains.
#   2. export to a plain BF16 model (same weights, conventional storage) for the harness.
#   3. GSM8K + ARC-C. ARC-C matters because the pilot scored BELOW the random floor --
#      76.7% of its answers could not be parsed at all.
set -u
LABEL="${1:?usage: run_eval.sh <label> <ckpt> [gsm8k_n] [arc_n]}"
CKPT="${2:?}"
GSM="${3:-250}"
ARC="${4:-300}"
RUN=artifacts/slq_bridge_20260726_094500
SCR=/tmp/claude-1000/-home-green-gpu-bonsai-pilot/4f2844a3-6fc9-4c4f-b32d-d83161217380/scratchpad
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-3}
cd /home/green-gpu/bonsai-pilot
say() { echo "[$(date +%H:%M:%S)][$LABEL] $*"; }

[ -f "$CKPT" ] || { say "no checkpoint at $CKPT -- skipping"; exit 1; }

say "1/3 distribution metrics (frozen 5-domain split, 512 x 2048)"
python3 -m slq_bridge.eval_binary --run "$RUN" --ckpt "$CKPT" --phase 20 --tag "$LABEL" \
  > "logs/eval_${LABEL}_dist.log" 2>&1 || say "  dist eval FAILED"

say "2/3 export to plain BF16"
rm -rf "$SCR/${LABEL}_hf"
python3 -m slq_bridge.export_binary_hf --ckpt "$CKPT" --phase 20 --out "$SCR/${LABEL}_hf" \
  > "logs/eval_${LABEL}_export.log" 2>&1 || { say "  export FAILED"; exit 1; }

say "3/3 GSM8K($GSM) + ARC-C($ARC)"
python3 -m slq_bridge.eval_tasks --run "$RUN" --model "$SCR/${LABEL}_hf" --label "$LABEL" \
  --gsm8k "$GSM" --humaneval 0 --arc "$ARC" --mmlu-pro 0 --seeds 43 --batch-size 16 \
  > "logs/eval_${LABEL}_tasks.log" 2>&1 || say "  task eval FAILED"
grep -E "gsm8k done|arc done" "logs/eval_${LABEL}_tasks.log" || true

# the exported BF16 copy is 3.8 GB and regenerable from the checkpoint in ~2 min
rm -rf "$SCR/${LABEL}_hf"
say "EVAL COMPLETE"
