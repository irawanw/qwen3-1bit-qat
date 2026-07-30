#!/usr/bin/env bash
# Fine damage sweep across the FIRST phase interval.
#
# The coarse curve (run_binary_damage_curve.sh) showed the untrained model goes from
# exact identity at c=0 to EAR 0.023 / KL 13.4 at c=2, then PLATEAUS -- phases 4..20 are
# all around KL 11. So essentially the whole usable transition is c < 2 (t < 0.72), and a
# schedule that is linear in the phase index spends ~90% of its token budget in a region
# where the weights barely move.
#
# This locates the cliff so the Stage C ramp can be paced by measured damage instead of
# by phase index.
set -u
RUN="${1:?usage: run_binary_cliff.sh <run_dir> [per_domain]}"
PD="${2:-20}"
LOGS="$RUN/logs"; mkdir -p "$LOGS"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export CUDA_VISIBLE_DEVICES=2
cd /home/green-gpu/bonsai-pilot

say() { echo "[$(date +%H:%M:%S)] $*"; }

for C in 0.05 0.1 0.2 0.35 0.5 0.75 1.0 1.5; do
  say "phase $C"
  python3 -m slq_bridge.eval_binary --run "$RUN" --phase "$C" --tag cliff \
      --per-domain "$PD" > "$LOGS/cliff_c${C}.log" 2>&1 \
    || { say "  phase $C FAILED (see $LOGS/cliff_c${C}.log)"; continue; }
  python3 -c "
import json
rows=[json.loads(l) for l in open('$RUN/metrics_distribution.jsonl')]
r=[x for x in rows if x.get('candidate_id')=='binary_cliff_c$C'][-1]
bd=r['by_domain']
print('   t=%7.4f dist_to_hard=%.4f | EAR %.5f KL %.5f NLLr %.4f | %s' % (
    r['temperature'], r['dist_to_hard'], r['ear_full'], r['kl_full'], r['nll_ratio'],
    '  '.join('%s %.4f' % (d[:4], bd[d]['kl_full']) for d in sorted(bd))))"
done
say "CLIFF SWEEP COMPLETE"
