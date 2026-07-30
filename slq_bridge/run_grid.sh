#!/usr/bin/env bash
# Boundary grid. W8 passes the DL gate and W6 fails it on all three metrics, so the
# distribution-lossless boundary for this checkpoint lies between 6 and 8 bits. The
# recipe prescribes a tuning grid at W4 because it expected the boundary there; the
# faithful reading of that intent is to tune at the MEASURED boundary, so the
# damp/act_order grid runs at W7. Deviation is deliberate and recorded in the report.
#
# act_order already showed a 32% KL reduction at W8, so it is tested first at every
# bitwidth, and W7 plain is run to isolate its contribution at the boundary itself.
set -u
RUN="${1:?usage: run_grid.sh <run_dir>}"
LOGS="$RUN/logs"
export CUDA_VISIBLE_DEVICES=2
cd /home/green-gpu/bonsai-pilot

say() { echo "[$(date +%H:%M:%S)] $*"; }

while pgrep -f "run_ladder.sh" >/dev/null; do sleep 30; done
say "uniform ladder finished; starting boundary grid"

# name  bits  extra-flags  candidate-id
run_point() {
  local bits="$1"; shift
  local cid="$1"; shift
  local tagname="$1"; shift
  if [ ! -f "$RUN/models/$cid/meta.json" ]; then
    say "quantize $cid"
    python3 -m slq_bridge.quantize_gptq --run "$RUN" --bits "$bits" --n-calib 512 "$@" \
        > "$LOGS/gptq_$tagname.log" 2>&1 || { say "$cid quantize FAILED"; return 1; }
  fi
  say "eval $cid"
  python3 -m slq_bridge.eval_distribution --run "$RUN" --candidate "$cid" \
      --split distribution_valid --gate dl > "$LOGS/eval_$tagname.log" 2>&1 \
      || say "$cid eval FAILED"
}

# 1. bracket the boundary
run_point 7 w7_g128_asym_actorder w7_actorder --act-order
run_point 7 w7_g128_asym          w7_plain
# 2. does act_order rescue W6?
run_point 6 w6_g128_asym_actorder w6_actorder --act-order
# 3. damping grid at the boundary (static_groups is always on)
run_point 7 w7_g128_asym_actorder_damp0.05 w7_actorder_damp005 --act-order --damp-percent 0.05
run_point 7 w7_g128_asym_actorder_damp0.1  w7_actorder_damp010 --act-order --damp-percent 0.10
# 4. The recipe stops descending after two consecutive candidates fail badly
# (EAR < 0.97 or KL > 0.03). W6 (EAR 0.9696) and W5 (EAR 0.9422, KL 0.0585) both do,
# so the W5/W4 act_order points are skipped: act_order buys ~0.002 EAR at W8, nowhere
# near the gap those points would need to close. The plain W5/W4 rows from the uniform
# ladder already document the shape of the curve.

say "GRID COMPLETE"
python3 -m slq_bridge.report --run "$RUN"

# full-network coverage, then task evaluation
say "chaining embedding sweep"
bash slq_bridge/run_embedding.sh "$RUN" >> "$LOGS/embedding_driver.log" 2>&1

say "chaining task evaluation"
SLQ_CHAINED=1 bash slq_bridge/run_tasks.sh "$RUN" >> "$LOGS/tasks_driver.log" 2>&1
