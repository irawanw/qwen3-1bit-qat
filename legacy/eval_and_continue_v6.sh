#!/bin/bash
# Waits for the current 12h v6 run to finish, runs a FULL eval at the 12h mark
# (GSM8K + HumanEval + 49-prompt wide + sign-flip gauge), then launches a second
# 12h to reach 24h total. GPU2 only.
set -u
cd /home/green-gpu/bonsai-pilot
export CUDA_VISIBLE_DEVICES=2
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=/usr/bin/python3
CL=eval_and_continue_v6.log
log(){ echo "[chain $(date +%H:%M:%S)] $*" | tee -a "$CL"; }

log "waiting for current 12h run (run_train_v6.sh) to finish..."
while pgrep -f "run_train_v6.sh" >/dev/null; do sleep 60; done
while pgrep -f "full_train.py" >/dev/null; do sleep 10; done
log "12h run done -> FULL EVAL at the 12h mark"

STEP=$($PY -c "import torch;print(torch.load('full_train.ckpt',map_location='cpu')['step'])" 2>/dev/null)
log "checkpoint step $STEP"

log "sign-flip gauge:"; $PY signflip_vs_bonsai.py 2>&1 | grep -vE "Loading" | tee -a "$CL"
log "GSM8K + HumanEval (student, baked, sys-prompt):"
$PY eval_bench.py --mode student --ckpt full_train.ckpt --dev cuda:0 --gsm8k 50 --humaneval 20 > eval_12h_bench.log 2>&1
grep -E "\[GSM8K\]|\[HumanEval\]|RESULT" eval_12h_bench.log | tee -a "$CL"
log "49-prompt wide probe:"
$PY eval_track_wide.py > eval_12h_wide.log 2>&1
grep -E "eval_track_wide|scored|open-ended" eval_12h_wide.log | tail -6 | tee -a "$CL"

log "eval done -> launching second 12h (to reach 24h total)"
setsid bash run_train_v6.sh 43200 >/dev/null 2>&1 &
setsid bash disk_guard_v6.sh >/dev/null 2>&1 &
log "second 12h + disk guard launched"
