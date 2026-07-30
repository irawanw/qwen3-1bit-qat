#!/bin/bash
set -u
cd /home/green-gpu/bonsai-pilot
export CUDA_VISIBLE_DEVICES=2
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=/usr/bin/python3
L=full_eval_final.log
echo "=== FULL EVAL @ ckpt step 420751 | $(date) ===" > $L
echo "--- sign-flip ---" >> $L
$PY signflip_vs_bonsai.py 2>/dev/null | grep -vE "^Loading" >> $L
echo "--- GSM8K 200 + HumanEval 164 (fixed harness) ---" >> $L
$PY eval_bench.py --mode student --ckpt full_train.ckpt --dev cuda:0 --gsm8k 200 --humaneval 164 >> $L 2>&1
echo "--- 49-prompt wide probe ---" >> $L
$PY eval_track_wide.py >> $L 2>&1
echo "=== FULL EVAL DONE $(date) ===" >> $L
