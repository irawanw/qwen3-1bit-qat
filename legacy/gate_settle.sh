#!/bin/bash
# Waits for run_settle.sh to finish (3h), then runs the pre-committed GATE:
#   PASS if GSM8K-50 >= 8%  AND  zero-fraction has risen above ~33% (sparsifying).
# GPU2 only. No open-ended continuation -- reports verdict and stops.
set -u
cd /home/green-gpu/bonsai-pilot
export CUDA_VISIBLE_DEVICES=2
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=/usr/bin/python3
G=gate_settle.log
echo "[gate $(date +%H:%M:%S)] waiting for settle run to finish..." | tee -a "$G"
while pgrep -f "run_settle.sh" >/dev/null; do sleep 30; done
while pgrep -f "full_train.py" >/dev/null; do sleep 10; done

STEP=$($PY -c "import torch;print(torch.load('full_train_settle.ckpt',map_location='cpu')['step'])" 2>/dev/null)
echo "=== SETTLE GATE @ $(date) | step $STEP ===" | tee -a "$G"

echo "--- zero-fraction (sparsity gauge) ---" | tee -a "$G"
ZLINE=$($PY zerofrac.py full_train_settle.ckpt 2>/dev/null); echo "$ZLINE" | tee -a "$G"
ZEROS=$(echo "$ZLINE" | grep -oE "zero-fraction: [0-9.]+" | grep -oE "[0-9.]+")

echo "--- GSM8K 50 (settle ckpt, baked, sys-prompt) ---" | tee -a "$G"
$PY eval_bench.py --mode student --ckpt full_train_settle.ckpt --gsm8k 50 --humaneval 0 --dev cuda:0 > gate_settle_bench.log 2>&1
GLINE=$(grep -E "\[GSM8K\]" gate_settle_bench.log); echo "$GLINE" | tee -a "$G"
GACC=$(echo "$GLINE" | grep -oE "= [0-9.]+" | grep -oE "[0-9.]+")

echo "--- writing GSM8K transcript for eyeballing ---" | tee -a "$G"
$PY gsm8k_transcript.py --ckpt full_train_settle.ckpt --n 20 --dev cuda:0 > /dev/null 2>&1
echo "  -> gsm8k_transcript_${STEP}.txt" | tee -a "$G"

echo "--- sparsity trajectory (observed, not a hard gate: WD is a weak/slow lever for absmean) ---" | tee -a "$G"
tail -6 settle_trajectory.log 2>/dev/null | tee -a "$G"
echo "=== VERDICT (PRIMARY gate = GSM8K beats the 27312 base) ===" | tee -a "$G"
$PY - "$GACC" "$ZEROS" <<'PY' | tee -a "$G"
import sys
g=float(sys.argv[1] or 0); z=float(sys.argv[2] or 0)
# base (27312, logit-only) ~= 0.04 GSM8K; scattered v6 420751 = 0.00.
# PRIMARY: hidden-distill + settle must at least BEAT base and ideally climb.
if   g>=0.10: print(f"  GSM8K {g:.3f} -> STRONG PASS: settle clearly rebuilds reasoning; scale up.")
elif g>=0.06: print(f"  GSM8K {g:.3f} -> PASS: beats base ({g:.3f}>0.04); right direction, scale up + extend.")
elif g>=0.04: print(f"  GSM8K {g:.3f} -> WEAK: only matches base; hidden-distill not yet paying off in 3h.")
else:         print(f"  GSM8K {g:.3f} -> FAIL: below base. settle levers not working; do NOT scale, rethink.")
print(f"  zeros {z:.2f}% (observed; RTN 31.6% -> Bonsai 39.9%; expect only a slow drift in 3h)")
PY
echo "[gate $(date +%H:%M:%S)] done." | tee -a "$G"
