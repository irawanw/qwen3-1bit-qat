#!/usr/bin/env bash
# Post-run evaluation for the 40M binary QAT run.
#
# Answers, in order of importance:
#   1. Did the corpus fix work? -- per-domain damage repair. `general` had ZERO coverage in
#      corpus_v5 and repaired only 39% of its binarization damage in the 20M pilot, versus
#      62-78% for the four covered domains. corpus_v6 adds science/academic/general. This is
#      a WITHIN-RUN comparison, so it is not confounded by the budget change.
#   2. Did the MCQ data fix answer formatting? -- the pilot's ARC-C score was BELOW the 25%
#      random floor because 76.7% of its answers could not be parsed at all.
#   3. Where does it sit overall vs the pilot and the BF16 baseline.
set -u
RUN=artifacts/slq_bridge_20260726_094500
CKPT=/home/green-gpu/bonsai-pilot/ckpt/binary_40M.ckpt
SCR=/tmp/claude-1000/-home-green-gpu-bonsai-pilot/4f2844a3-6fc9-4c4f-b32d-d83161217380/scratchpad
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export CUDA_VISIBLE_DEVICES=3
cd /home/green-gpu/bonsai-pilot
say() { echo "[$(date +%H:%M:%S)] $*"; }

say "1/3 distribution metrics on the frozen 5-domain split (512 x 2048)"
python3 -m slq_bridge.eval_binary --run "$RUN" --ckpt "$CKPT" --phase 20 --tag t40M \
  > logs/eval_40M_dist.log 2>&1 || say "  FAILED (logs/eval_40M_dist.log)"

python3 - <<'PY'
import json
RUN="artifacts/slq_bridge_20260726_094500"
rows=[json.loads(l) for l in open(f"{RUN}/metrics_distribution.jsonl")]
def get(cid):
    r=[x for x in rows if x.get("candidate_id")==cid]
    return r[-1] if r else None
new, pilot, cold = get("binary_t40M_c20"), get("binary_pilot20M_c20"), get("binary_damage_c20")
if not new: raise SystemExit("no row for the 40M run")
print("\n=== overall ===")
print(f"{'model':22s} {'EAR':>8s} {'KL':>8s} {'NLLr':>7s} {'top1':>7s}")
for lbl,r in (("1-bit untrained",cold),("1-bit 20M pilot",pilot),("1-bit 40M (new)",new)):
    if r: print(f"{lbl:22s} {r['ear_full']:8.4f} {r['kl_full']:8.3f} {r['nll_ratio']:7.3f} {r['top1_agreement']:7.4f}")

print("\n=== per-domain damage repaired (the corpus test) ===")
print(f"{'domain':11s} {'cold KL':>9s} {'pilot KL':>9s} {'40M KL':>8s} {'pilot rep':>10s} {'40M rep':>9s}  corpus")
cov={'code':'v5','chat':'v5','reasoning':'v5','tools':'v5','general':'v6 (NEW)'}
for d in sorted(new["by_domain"]):
    c=cold["by_domain"][d]["kl_full"]; p=pilot["by_domain"][d]["kl_full"]; n=new["by_domain"][d]["kl_full"]
    print(f"{d:11s} {c:9.3f} {p:9.3f} {n:8.3f} {100*(c-p)/c:9.1f}% {100*(c-n)/c:8.1f}%  {cov.get(d,'?')}")
print("\n`general` is the control: it had NO coverage in corpus_v5 and repaired 39% in the")
print("pilot. If its repair now approaches the covered domains, the corpus diagnosis holds.")
PY

say "2/3 export to a plain BF16 model for the task harness"
python3 -m slq_bridge.export_binary_hf --ckpt "$CKPT" --phase 20 --out "$SCR/t40M_hf" \
  > logs/eval_40M_export.log 2>&1 || say "  FAILED (logs/eval_40M_export.log)"

say "3/3 GSM8K + ARC-C"
python3 -m slq_bridge.eval_tasks --run "$RUN" --model "$SCR/t40M_hf" --label t40M \
  --gsm8k 250 --humaneval 0 --arc 300 --mmlu-pro 0 --seeds 43 --batch-size 16 \
  > logs/eval_40M_tasks.log 2>&1 || say "  FAILED (logs/eval_40M_tasks.log)"
grep -E "gsm8k done|arc done" logs/eval_40M_tasks.log

echo
echo "reference points: BF16 GSM8K .8046 ARC-C .7875 | Bonsai-1.7B GSM8K .663"
echo "                  20M pilot GSM8K .008 ARC-C .063 (76.7% unparseable)"
say "40M EVAL COMPLETE"
