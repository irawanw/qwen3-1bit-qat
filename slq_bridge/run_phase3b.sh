#!/usr/bin/env bash
# Phase 3 continuation: materialize and measure the RECTIFIED allocations.
#
# The first ILP pass minimised predicted KL over raw Shapley marginals, and because
# ~8% of those marginals were negative (measurement noise -- a group cannot reduce KL
# by losing precision), the solver spent the whole budget harvesting them: at a 6.0-bit
# budget it assigned 8 groups to 2 bits for a predicted KL of -0.114. Marginals are now
# clamped at zero and made monotone in bitwidth before solving.
#
# The un-rectified budget-6.0 candidate is measured first, on purpose: its predicted KL
# was -0.114, so the measured value quantifies how badly the raw solution was fitting
# noise. That is the recipe's prediction-error calibration point.
set -u
RUN="${1:?usage: run_phase3b.sh <run_dir>}"
LOGS="$RUN/logs"
export CUDA_VISIBLE_DEVICES=2
cd /home/green-gpu/bonsai-pilot

say() { echo "[$(date +%H:%M:%S)] $*"; }

measure_one() {   # $1 = candidate id
  local CID="$1"
  python3 -m slq_bridge.eval_distribution --run "$RUN" --candidate "$CID" \
      --split distribution_valid --gate dl > "$LOGS/eval_${CID}.log" 2>&1 || return 1
  python3 -c "
import json
rows=[json.loads(l) for l in open('$RUN/metrics_distribution.jsonl')]
r=[x for x in rows if x.get('candidate_id')=='$CID'][-1]
print(r['ear_full'], r['kl_full'], r['nll_ratio'], r['effective_whole_model_bpp'])"
}

# ---- calibration point: the noise-exploiting allocation, measured -------------
UNRECT=mixed_b6_c24b796ed72b09eb
if [ -f "$RUN/models/$UNRECT/meta.json" ]; then
  say "measuring UN-RECTIFIED $UNRECT (predicted KL was -0.1139)"
  if OUT=$(measure_one "$UNRECT"); then
    say "  un-rectified measured: EAR/KL/NLL/bpp = $OUT"
  else
    say "  un-rectified eval FAILED"
  fi
fi

# ---- rectified ladder, descending -------------------------------------------
FAILS=0
for A in $(python3 -c "
import json
rows=[json.loads(l) for l in open('$RUN/allocations.jsonl')]
rows=[r for r in rows if r.get('rectified') and r['permutations']==32]
seen={}
for r in rows: seen[r['budget_requested']]=r
print(' '.join(seen[b]['path'] for b in sorted(seen, reverse=True)))
"); do
  read -r BUD PRED CID <<<"$(python3 -c "
import json;s=json.load(open('$RUN/$A'))
print(s['budget_requested'], s['predicted_kl'], f\"mixed_b{s['budget_requested']:g}_{s['allocation_hash']}\")")"
  if [ ! -f "$RUN/models/$CID/meta.json" ]; then
    say "materialize budget $BUD -> $CID"
    python3 -m slq_bridge.materialize --run "$RUN" --allocation "$A" \
        > "$LOGS/materialize_${CID}.log" 2>&1 || { say "  materialize FAILED"; continue; }
  fi
  say "eval $CID (predicted KL $PRED)"
  OUT=$(measure_one "$CID") || { say "  eval FAILED"; continue; }
  read -r EAR KL NLL BPP <<<"$OUT"
  RATIO=$(python3 -c "p=abs($PRED); print(0.0 if p==0 else abs($KL-$PRED)/p)")
  say "  EAR=$EAR KL=$KL NLL=$NLL whole_bpp=$BPP | pred_err=$RATIO"
  if [ "$(python3 -c "print(1 if $RATIO > 0.20 else 0)")" = "1" ]; then
    say "  NOTE: prediction error >20% -- ILP estimate is advisory only for this point"
  fi
  if [ "$(python3 -c "print(1 if ($EAR < 0.97 or $KL > 0.03) else 0)")" = "1" ]; then
    FAILS=$((FAILS+1)); say "  bad failure ($FAILS consecutive)"
    [ "$FAILS" -ge 2 ] && { say "two consecutive bad failures -> stop descending"; break; }
  else
    FAILS=0
  fi
done

say "PHASE 3 COMPLETE"
python3 -m slq_bridge.report --run "$RUN"
