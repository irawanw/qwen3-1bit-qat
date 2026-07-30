#!/usr/bin/env bash
# Untrained damage curve across the tanh schedule.
#
# Answers two things needed before Stage C:
#   1. PACING -- how much distribution damage each phase actually inflicts. The phase
#      index is not proportional to damage (dist_to_hard is already 0.30 at phase 5),
#      so a uniform token budget per phase would spend the run in the wrong place.
#   2. A per-domain baseline for the corpus-composition question: which of the five
#      frozen eval domains degrade first, before any training has happened.
#
# No checkpoint is loaded -- this is the bare progressive quantizer applied to the
# pretrained weights, so it is a property of the schedule, not of any training run.
set -u
RUN="${1:?usage: run_binary_damage_curve.sh <run_dir> [per_domain]}"
PD="${2:-20}"
LOGS="$RUN/logs"; mkdir -p "$LOGS"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export CUDA_VISIBLE_DEVICES=2
cd /home/green-gpu/bonsai-pilot

say() { echo "[$(date +%H:%M:%S)] $*"; }

for C in 0 2 4 6 8 10 12 14 17 20; do
  say "phase $C"
  python3 -m slq_bridge.eval_binary --run "$RUN" --phase "$C" --tag damage \
      --per-domain "$PD" > "$LOGS/damage_c${C}.log" 2>&1 \
    || { say "  phase $C FAILED (see $LOGS/damage_c${C}.log)"; continue; }
  python3 -c "
import json
rows=[json.loads(l) for l in open('$RUN/metrics_distribution.jsonl')]
r=[x for x in rows if x.get('candidate_id')=='binary_damage_c$C'][-1]
bd=r['by_domain']
print('   t=%7.3f dist_to_hard=%.4f | EAR %.5f KL %.5f NLLr %.4f | %s' % (
    r['temperature'], r['dist_to_hard'], r['ear_full'], r['kl_full'], r['nll_ratio'],
    '  '.join('%s %.4f' % (d[:4], bd[d]['kl_full']) for d in sorted(bd))))"
done
say "DAMAGE CURVE COMPLETE"
