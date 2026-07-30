#!/usr/bin/env bash
# Recovery + finish driver.
#
# The first embedding sweep aborted on a selection bug (Phase 0 rows share the
# candidate_id field but carry no bpp), so the task driver fell back to the
# transformer-only candidates. The W8 transformer-only task eval is worth keeping --
# it is the TL evidence for the transformer-bridge-pass claim -- but the W7
# transformer-only eval is not the best use of the next 3 GPU-hours, because a
# full-network variant is strictly more quantized and therefore bounds its base.
#
# So: wait for the in-flight eval, run the (fixed) embedding sweep, then task-eval the
# best full-network finalists.
set -u
RUN="${1:?usage: run_finish.sh <run_dir>}"
LOGS="$RUN/logs"
export CUDA_VISIBLE_DEVICES=2
cd /home/green-gpu/bonsai-pilot

say() { echo "[$(date +%H:%M:%S)] $*"; }

while pgrep -f "slq_bridge.eval_tasks" >/dev/null; do sleep 60; done
say "in-flight task eval finished"

say "embedding sweep (fixed selection)"
bash slq_bridge/run_embedding.sh "$RUN" >> "$LOGS/embedding_driver.log" 2>&1
say "embedding sweep returned"

FINALISTS=$(python3 - "$RUN" <<'PY'
import json, os, sys
run = sys.argv[1]
seen = {}
for line in open(os.path.join(run, "metrics_distribution.jsonl")):
    r = json.loads(line)
    if (r.get("candidate_id") and r.get("ear_full") is not None
            and r.get("effective_whole_model_bpp") is not None
            and "smoke" not in r["candidate_id"]):
        seen[r["candidate_id"]] = r
done_labels = set()
p = os.path.join(run, "metrics_task.jsonl")
if os.path.exists(p):
    for line in open(p):
        done_labels.add(json.loads(line)["label"])

def dl(r):
    return (r["ear_full"] >= 0.990 and r["kl_full"] <= 0.010 and r["nll_ratio"] <= 1.010)

def near(r):
    return (not dl(r)) and r["kl_full"] <= 0.005 and r["nll_ratio"] <= 1.005

full = [r for r in seen.values() if "__emb" in r["candidate_id"]
        and r["candidate_id"] not in done_labels]
picks = []
for pred in (dl, near):
    ok = sorted([r for r in full if pred(r)],
                key=lambda r: (round(r["effective_whole_model_bpp"], 2), -r["ear_full"]))
    if ok:
        picks.append(ok[0]["candidate_id"])
print(" ".join(picks[:2]))
PY
)
say "full-network finalists for task eval: ${FINALISTS:-none}"

for C in $FINALISTS; do
  say "task eval $C"
  python3 -m slq_bridge.eval_tasks --run "$RUN" --candidate "$C" --label "$C" \
      > "$LOGS/task_$C.log" 2>&1 || say "task eval $C FAILED"
done

say "ALL PHASES COMPLETE"
python3 -m slq_bridge.report --run "$RUN"
python3 -m slq_bridge.phase2_summary --run "$RUN" > /dev/null
say "phase_2_summary.md written"
