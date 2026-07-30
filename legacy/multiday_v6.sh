#!/bin/bash
# Rolling multi-day supervisor for the v6 recipe. Repeats: [train 12h] -> [full eval]
# -> [append trend row] until BLOCKS reached or stopped. GPU2 only. Crash-proof:
# each train block is run_train_v6.sh (auto-resumes from full_train.ckpt).
#
# Usage: setsid bash multiday_v6.sh [BLOCKS] [BLOCK_SECS]   (default 6 blocks x 12h = 3 days)
# The CURRENT running 12h block is NOT touched; this waits for it, evals, then continues.
set -u
cd /home/green-gpu/bonsai-pilot
export CUDA_VISIBLE_DEVICES=2
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=/usr/bin/python3
BLOCKS="${1:-6}"          # how many 12h blocks total to reach (~3 days)
BLOCK="${2:-43200}"       # seconds per block
ML=multiday_v6.log
TREND=trend_v6.tsv
log(){ echo "[multiday $(date +%m-%d_%H:%M:%S)] $*" | tee -a "$ML"; }

[ -f "$TREND" ] || echo -e "ts\tstep\tsignflip_avg\tgsm8k_50\thumaneval_20\twide_reason_12" > "$TREND"

# keep a disk guard alive for the whole campaign
( while true; do pgrep -f "run_train_v6.sh|full_train.py" >/dev/null || sleep 30
    free=$(df --output=avail -BG / | tail -1 | tr -dc '0-9')
    echo "[diskguard-md $(date +%H:%M:%S)] ${free}GB free" >> disk_guard.log
    if [ "${free:-999}" -lt 12 ]; then
      echo "[diskguard-md CRITICAL <12GB -> STOP]" >> disk_guard.log
      pkill -f run_train_v6.sh; pkill -TERM -f full_train.py; touch STOP_MULTIDAY; break; fi
    sleep 300; done ) &
GUARD=$!

eval_now(){
  local tag="$1"
  log "FULL EVAL ($tag)"
  local STEP=$($PY -c "import torch;print(torch.load('full_train.ckpt',map_location='cpu')['step'])" 2>/dev/null)
  local SF=$($PY signflip_vs_bonsai.py 2>/dev/null | grep -oE "OUR STUDENT.*[0-9]+\.[0-9]+%" | grep -oE "[0-9]+\.[0-9]+" | head -1)
  $PY eval_bench.py --mode student --ckpt full_train.ckpt --dev cuda:0 --gsm8k 50 --humaneval 20 > "eval_${tag}_bench.log" 2>&1
  local G=$(grep -oE "\[GSM8K\] [0-9]+/50" "eval_${tag}_bench.log" | grep -oE "[0-9]+/50" | head -1)
  local H=$(grep -oE "\[HumanEval\] [0-9]+/20" "eval_${tag}_bench.log" | grep -oE "[0-9]+/20" | head -1)
  $PY eval_track_wide.py > "eval_${tag}_wide.log" 2>&1
  local R=$(grep -oE "reasoning[[:space:]]+[0-9]+/12" "eval_${tag}_wide.log" | grep -oE "[0-9]+/12" | head -1)
  echo -e "$(date +%s)\t${STEP}\t${SF}\t${G}\t${H}\t${R}" >> "$TREND"
  log "trend row -> step ${STEP} | signflip ${SF}% | GSM8K ${G} | HumanEval ${H} | wide-reason ${R}"
}

# --- block 0: wait for the currently-running 12h block, then eval (this is the 24h mark) ---
log "waiting for the in-flight 12h block to finish (24h mark)..."
while pgrep -f "run_train_v6.sh" >/dev/null; do sleep 60; done
while pgrep -f "full_train.py" >/dev/null; do sleep 10; done
eval_now "24h"
done_blocks=2   # 12h (already evaled) + this 24h block

# --- remaining blocks up to BLOCKS ---
while [ "$done_blocks" -lt "$BLOCKS" ]; do
  [ -f STOP_MULTIDAY ] && { log "STOP_MULTIDAY present -> ending"; break; }
  log "launching train block $((done_blocks+1))/${BLOCKS} (${BLOCK}s)"
  bash run_train_v6.sh "$BLOCK"
  done_blocks=$((done_blocks+1))
  eval_now "b${done_blocks}"
done

log "campaign done ($done_blocks blocks). trend:"; cat "$TREND" | tee -a "$ML"
kill "$GUARD" 2>/dev/null
