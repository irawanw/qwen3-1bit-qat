#!/usr/bin/env bash
# Post-pilot evaluation: score the trained 1-bit model on the FROZEN splits with the same
# harness, gates and FP32 head used for the whole PTQ ladder, so the number is directly
# comparable to W8 (KL 0.0012) / W4 (KL 0.095) and to the untrained hard model (KL 11.86).
#
# Two passes:
#   1. --per-domain 20  (100 seqs)  -- matched to run_binary_damage_curve.sh, so trained
#      vs untrained is an apples-to-apples comparison at identical sampling.
#   2. full distribution_valid (512 seqs) -- the number of record.
set -u
RUN="${1:-artifacts/slq_bridge_20260726_094500}"
CKPT="${2:-/home/green-gpu/bonsai-pilot/ckpt/binary_pilot.ckpt}"
LOGS="$RUN/logs"; mkdir -p "$LOGS"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export CUDA_VISIBLE_DEVICES=2
cd /home/green-gpu/bonsai-pilot

say() { echo "[$(date +%H:%M:%S)] $*"; }

show() {  # $1 = candidate id
  python3 -c "
import json
rows=[json.loads(l) for l in open('$RUN/metrics_distribution.jsonl')]
r=[x for x in rows if x.get('candidate_id')=='$1'][-1]
print('   EAR %.5f | KL %.5f | NLLr %.4f | top1 %.4f | whole_bpp %.4f | %s' % (
    r['ear_full'], r['kl_full'], r['nll_ratio'], r['top1_agreement'],
    r['effective_whole_model_bpp'], r['status']))
bd=r.get('by_domain') or {}
for d in sorted(bd):
    print('     %-10s EAR %.5f  KL %.5f  NLLr %.4f' % (
        d, bd[d]['ear_full'], bd[d]['kl_full'], bd[d]['nll_ratio']))"
}

say "pass 1: matched sampling (per-domain 20) vs the untrained damage curve"
python3 -m slq_bridge.eval_binary --run "$RUN" --ckpt "$CKPT" --phase 20 \
    --tag pilot20M_m --per-domain 20 > "$LOGS/pilot_eval_matched.log" 2>&1 \
  && show binary_pilot20M_m_c20 || say "  FAILED (see $LOGS/pilot_eval_matched.log)"

say "untrained reference at the same phase and sampling:"
show binary_damage_c20

say "pass 2: full distribution_valid (512 seqs) -- number of record"
python3 -m slq_bridge.eval_binary --run "$RUN" --ckpt "$CKPT" --phase 20 \
    --tag pilot20M > "$LOGS/pilot_eval_full.log" 2>&1 \
  && show binary_pilot20M_c20 || say "  FAILED (see $LOGS/pilot_eval_full.log)"

say "PILOT EVAL COMPLETE"
