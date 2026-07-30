#!/usr/bin/env bash
# Phase 3 (execution-prompt milestone 4): mixed bit allocation.
#
#   1. Shapley sensitivity at 8 permutations, then 16.
#      Target bitwidths are sharded across the two approved GPUs (2 and 3), since the
#      sweep is independent per bitwidth, then merged.
#   2. Convergence check: >=90% allocation agreement and quartile Spearman >=0.90,
#      else escalate to 32 permutations.
#   3. ILP over budgets descending [6.0 .. 3.3].
#   4. Materialize + measure each, stopping after two consecutive bad failures
#      (EAR < 0.97 or KL > 0.03), per the recipe's stop rule.
set -u
RUN="${1:?usage: run_phase3.sh <run_dir>}"
LOGS="$RUN/logs"
cd /home/green-gpu/bonsai-pilot

say() { echo "[$(date +%H:%M:%S)] $*"; }

# the allocator needs the full 2..8 candidate pool
while pgrep -f "slq_bridge.quantize_gptq" >/dev/null; do sleep 30; done
say "candidate pool complete"

sensitivity_at() {   # $1 = permutations
  local P="$1"
  [ -f "$RUN/reports/sensitivity_p${P}.json" ] && { say "sensitivity p$P already done"; return 0; }
  say "sensitivity p$P: bits 2,3,4 on GPU2 | bits 5,6,7 on GPU3"
  CUDA_VISIBLE_DEVICES=2 python3 -m slq_bridge.sensitivity --run "$RUN" \
      --permutations "$P" --bits 2 3 4 --suffix "_shardA" \
      > "$LOGS/sensitivity_p${P}_A.log" 2>&1 &
  local pa=$!
  CUDA_VISIBLE_DEVICES=3 python3 -m slq_bridge.sensitivity --run "$RUN" \
      --permutations "$P" --bits 5 6 7 --suffix "_shardB" \
      > "$LOGS/sensitivity_p${P}_B.log" 2>&1 &
  local pb=$!
  wait $pa || { say "shard A p$P FAILED"; return 1; }
  wait $pb || { say "shard B p$P FAILED"; return 1; }
  python3 -m slq_bridge.merge_sensitivity --run "$RUN" --permutations "$P" \
      >> "$LOGS/sensitivity_p${P}_A.log" 2>&1
}

sensitivity_at 8  || exit 1
sensitivity_at 16 || exit 1

say "convergence check 8 vs 16"
python3 -m slq_bridge.check_convergence --run "$RUN" > "$LOGS/sensitivity_convergence.log" 2>&1
grep -E '"stable"|"allocation_agreement"|"min_quartile_spearman"|recommendation' \
    "$LOGS/sensitivity_convergence.log" || true

PERM=16
if ! grep -q '"stable": true' "$LOGS/sensitivity_convergence.log"; then
  say "unstable -> escalating to 32 permutations per the convergence rule"
  sensitivity_at 32 && PERM=32
fi

say "ILP over descending budgets (permutations=$PERM)"
python3 -m slq_bridge.solve_allocation --run "$RUN" --permutations "$PERM" \
    > "$LOGS/allocation.log" 2>&1 || { say "ILP FAILED"; exit 1; }
tail -15 "$LOGS/allocation.log"

export CUDA_VISIBLE_DEVICES=2
FAILS=0
for A in $(python3 -c "
import json,os
rows=[json.loads(l) for l in open('$RUN/allocations.jsonl')]
rows=[r for r in rows if r['permutations']==$PERM]
seen={}
for r in rows: seen[r['budget_requested']]=r
print(' '.join(seen[b]['path'] for b in sorted(seen, reverse=True)))
"); do
  CID=$(python3 -c "
import json;s=json.load(open('$RUN/$A'));print(f\"mixed_b{s['budget_requested']:g}_{s['allocation_hash']}\")")
  if [ ! -f "$RUN/models/$CID/meta.json" ]; then
    say "materialize $CID"
    python3 -m slq_bridge.materialize --run "$RUN" --allocation "$A" \
        > "$LOGS/materialize_${CID}.log" 2>&1 || { say "materialize $CID FAILED"; continue; }
  fi
  say "eval $CID"
  python3 -m slq_bridge.eval_distribution --run "$RUN" --candidate "$CID" \
      --split distribution_valid --gate dl > "$LOGS/eval_${CID}.log" 2>&1 \
      || { say "eval $CID FAILED"; continue; }

  read -r EAR KL BPP <<<"$(python3 -c "
import json
rows=[json.loads(l) for l in open('$RUN/metrics_distribution.jsonl')]
r=[x for x in rows if x.get('candidate_id')=='$CID'][-1]
print(r['ear_full'], r['kl_full'], r['effective_whole_model_bpp'])")"
  say "  $CID: EAR=$EAR KL=$KL whole_bpp=$BPP"
  if [ "$(python3 -c "print(1 if ($EAR < 0.97 or $KL > 0.03) else 0)")" = "1" ]; then
    FAILS=$((FAILS+1)); say "  bad failure ($FAILS consecutive)"
    [ "$FAILS" -ge 2 ] && { say "two consecutive bad failures -> stop descending"; break; }
  else
    FAILS=0
  fi
done

say "PHASE 3 COMPLETE"
python3 -m slq_bridge.report --run "$RUN"
