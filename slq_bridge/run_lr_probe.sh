#!/usr/bin/env bash
# Learning-rate probe for binary QAT, run at --hold-phase 0.
#
# At phase 0 the quantizer F(x,t)=tanh(tx)/tanh(t) with t=0 is EXACTLY the identity, so
# the student starts as a bit-exact copy of the teacher and the quantizer contributes
# nothing. Whatever the losses do here is the optimizer and the loss blend alone.
#
# Why this exists: the first pilot (peak lr 2e-4, the value the ternary run used) drove
# BOTH losses past their best and plateaued there --
#     step    0  kl 0.0005  lm 1.736     (student == teacher)
#     step  150  kl 0.323   lm 0.676     (lr 6e-5, best lm)
#     step 1000  kl 0.805   lm 1.131     (lr 2e-4, both worse, flat)
# all at t <= 0.002, i.e. with quantization inert. The ternary run FROZE the tied
# embedding; this one trains all 1.72B params, including the 311M-parameter tied
# embedding/LM head, so it does not inherit that learning rate.
#
# Good arm = lm keeps falling while kl stays small.
set -u
SCR=/tmp/claude-1000/-home-green-gpu-bonsai-pilot/4f2844a3-6fc9-4c4f-b32d-d83161217380/scratchpad
STEPS="${1:-300}"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export CUDA_VISIBLE_DEVICES=2,3
cd /home/green-gpu/bonsai-pilot
mkdir -p logs

run_one() {  # $1 tag  $2 lr  $3 lm_w
  local TAG="$1" LR="$2" LMW="$3"
  rm -f "$SCR/lrprobe.ckpt"
  python3 full_train_progressive.py \
    --quant binary --cache teacher_cache_v6_npy --split-layer 16 --dev cuda:0 --dev2 cuda:1 \
    --hold-phase 0 \
    --exclude-idx artifacts/slq_bridge_20260726_094500/splits/train_exclude_idx.npy \
    --ckpt "$SCR/lrprobe.ckpt" --no-resume --max-steps "$STEPS" --bs 4 --max-train-len 384 \
    --lr "$LR" --min-lr "$LR" --warmup-steps 50 --sched-start 0 --sched-total 100000000 \
    --lm-w "$LMW" --log-every 50 --save-every 100000 --gen-every 100000 \
    > "logs/lrprobe_${TAG}.log" 2>&1
  echo "--- lr=$LR lm_w=$LMW ---"
  grep -E "^\[step" "logs/lrprobe_${TAG}.log" | awk 'NR==1 || NR%2==1' \
    | sed -E 's/\| hid.*phase/| phase/; s/\| [0-9]+ tok.*//' | sed 's/^/    /'
}

echo "baseline at step 0 is kl ~0.0005 / lm ~1.736 (student == teacher)"
run_one lr1e-5  1e-5 0.5
run_one lr3e-5  3e-5 0.5
run_one lr1e-4  1e-4 0.5
run_one lr3e-5_lmw0.1 3e-5 0.1
echo "LR PROBE COMPLETE"
