#!/usr/bin/env bash
# Phase 2 ladder driver: finish the W8 act_order diagnostic, then W6/W5/W4.
# Each step is idempotent-ish: quantize_gptq refuses to overwrite an existing
# candidate, so a rerun after a crash resumes at the first missing candidate.
set -u
RUN="${1:?usage: run_ladder.sh <run_dir>}"
LOGS="$RUN/logs"
export CUDA_VISIBLE_DEVICES=2
cd /home/green-gpu/bonsai-pilot

say() { echo "[$(date +%H:%M:%S)] $*"; }

# 1. the act_order W8 diagnostic launched earlier
while pgrep -f "quantize_gptq.*--bits 8.*--act-order" >/dev/null; do sleep 20; done
if [ -f "$RUN/models/w8_g128_asym_actorder/meta.json" ]; then
  say "eval w8 act_order"
  python3 -m slq_bridge.eval_distribution --run "$RUN" \
      --candidate w8_g128_asym_actorder --split distribution_valid \
      --gate w8_sanity >> "$LOGS/eval_w8_actorder.log" 2>&1
fi

# 2. the uniform ladder
for BITS in 6 5 4; do
  say "quantize W$BITS"
  python3 -m slq_bridge.quantize_gptq --run "$RUN" --bits "$BITS" --n-calib 512 \
      > "$LOGS/gptq_w$BITS.log" 2>&1 || { say "W$BITS quantize FAILED"; continue; }
  say "eval W$BITS"
  python3 -m slq_bridge.eval_distribution --run "$RUN" \
      --candidate "w${BITS}_g128_asym" --split distribution_valid --gate dl \
      > "$LOGS/eval_w$BITS.log" 2>&1 || say "W$BITS eval FAILED"
done

# 3. matched-noise control at the bottom of the ladder
say "matched-noise control on W4"
python3 -m slq_bridge.diagnose_ear --run "$RUN" --candidate w4_g128_asym --limit 64 \
    > "$LOGS/diagnose_w4.log" 2>&1 || say "W4 diagnostic FAILED"

say "LADDER COMPLETE"
python3 -m slq_bridge.report --run "$RUN"
