#!/usr/bin/env bash
# Full-network coverage sweep: take the best DL-passing transformer-only candidate and
# add the tied embedding/LM head at 8/6/5/4 bits, holding the transformer fixed.
#
# The transformer-only candidates cannot go below 9.60 whole-model bpp (W8) no matter
# how good they are, because the 311M-parameter tied tensor stays BF16. This sweep is
# what turns a `transformer-bridge-pass` into a `full-network-bridge-pass` number.
set -u
RUN="${1:?usage: run_embedding.sh <run_dir>}"
LOGS="$RUN/logs"
export CUDA_VISIBLE_DEVICES=2
cd /home/green-gpu/bonsai-pilot

say() { echo "[$(date +%H:%M:%S)] $*"; }

# Two bases, because the DL gate's binding constraint is EAR, which Phase 0 showed
# sits closest to this model's numerical floor. The best DL-passing candidate is the
# formally defensible bridge; the best near-lossless one (KL and NLL comfortably inside
# the gate, EAR just under) is the practically interesting one and is 1.4 bpp cheaper.
# Measuring both is what lets the final report name a bridge AND a next candidate.
BASES=$(python3 - "$RUN" <<'PY'
import json, os, sys
run = sys.argv[1]
seen = {}
for line in open(os.path.join(run, "metrics_distribution.jsonl")):
    r = json.loads(line)
    # Phase 0 identity/noise rows and matched-noise controls also carry candidate_id
    # but have no bpp accounting; requiring the bpp field keeps them out.
    if (r.get("candidate_id") and r.get("ear_full") is not None
            and r.get("effective_whole_model_bpp") is not None
            and "smoke" not in r["candidate_id"]):
        seen[r["candidate_id"]] = r
cands = [r for r in seen.values() if not r.get("embedding")
         and "__emb" not in r["candidate_id"]]

def dl(r):
    return (r["ear_full"] >= 0.990 and r["kl_full"] <= 0.010 and r["nll_ratio"] <= 1.010)

def near(r):
    return (not dl(r)) and r["kl_full"] <= 0.005 and r["nll_ratio"] <= 1.005

def rank(rs):
    rs.sort(key=lambda r: (round(r["effective_whole_model_bpp"], 2), -r["ear_full"]))
    return rs[0]["candidate_id"] if rs else None

out = [c for c in (rank([r for r in cands if dl(r)]),
                   rank([r for r in cands if near(r)])) if c]
print(" ".join(out))
PY
)

if [ -z "$BASES" ]; then
  say "no suitable transformer candidate; skipping embedding sweep"
  exit 0
fi
say "embedding sweep on base candidates: $BASES"

for BASE in $BASES; do
  for B in 8 6 5 4; do
    CID="${BASE}__emb${B}"
    if [ ! -f "$RUN/models/$CID/meta.json" ]; then
      say "quantize embedding @ ${B} bits on $BASE"
      python3 -m slq_bridge.quantize_embedding --run "$RUN" --candidate "$BASE" --bits "$B" \
          > "$LOGS/emb_${BASE}_${B}.log" 2>&1 || { say "$CID FAILED"; continue; }
    fi
    say "eval $CID"
    python3 -m slq_bridge.eval_distribution --run "$RUN" --candidate "$CID" \
        --split distribution_valid --gate dl > "$LOGS/eval_${CID}.log" 2>&1 \
        || say "eval $CID FAILED"
  done
done

say "EMBEDDING SWEEP COMPLETE"
python3 -m slq_bridge.report --run "$RUN"
