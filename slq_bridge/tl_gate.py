"""python -m slq_bridge.tl_gate --candidate <label> -- formal task-lossless gate.

The TL gate has three conditions, and the third one needs per-example pairing rather
than aggregate scores:

    1. mean_j(recovery_j) >= 0.990
    2. no benchmark recovery < 0.970
    3. paired bootstrap 95% lower bound on the mean score delta >= -1.0 percentage point

Condition 3 is what stops a collapsed capability from hiding behind sampling luck.
Because the baseline and the candidate were run on identical prompts with identical
seeds, deltas can be paired per example, which removes prompt difficulty from the
variance and makes the interval much tighter than comparing two independent scores.

Resampling is done within each benchmark independently (examples are exchangeable
inside a benchmark, not across), then averaged across benchmarks the same way the
point estimate is.
"""
import argparse
import json
import os

import numpy as np

from . import common

ID_FIELDS = {"gsm8k": "gold", "humaneval": "task_id", "arc": "id", "mmlu_pro": "question_id"}
FILE_TO_BENCH = {"gsm8k": "gsm8k", "humaneval": "humaneval_plus",
                 "arc": "arc_challenge", "mmlu_pro": "mmlu_pro"}


def load_correct(run, label, stem, seeds):
    """-> (per-example mean correctness over seeds, identifiers) or None."""
    d = os.path.join(run, "logs", f"task_outputs_{label}")
    per_seed, ids = [], None
    for s in seeds:
        p = os.path.join(d, f"{stem}_seed{s}.jsonl")
        if not os.path.exists(p):
            return None
        rows = [json.loads(l) for l in open(p)]
        per_seed.append(np.array([1.0 if r["correct"] else 0.0 for r in rows]))
        key = ID_FIELDS.get(stem)
        cur = [str(r.get(key)) for r in rows] if key else list(range(len(rows)))
        if ids is None:
            ids = cur
        elif ids != cur:
            raise SystemExit(f"{label}/{stem}: example order differs across seeds")
    n = min(len(x) for x in per_seed)
    return np.mean([x[:n] for x in per_seed], axis=0), ids[:n]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default=None)
    ap.add_argument("--baseline", default="bf16_baseline")
    ap.add_argument("--candidate", required=True)
    ap.add_argument("--n-boot", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=20260726)
    a = ap.parse_args()

    run = common.resolve_run(a.run)
    tasks = {}
    for line in open(os.path.join(run, "metrics_task.jsonl")):
        r = json.loads(line)
        tasks[r["label"]] = r
    base_row, cand_row = tasks[a.baseline], tasks[a.candidate]
    seeds = sorted(set(base_row["seeds"]) & set(cand_row["seeds"]))

    rng = np.random.default_rng(a.seed)
    per_bench, boots = {}, []
    for stem, bench in FILE_TO_BENCH.items():
        b = load_correct(run, a.baseline, stem, seeds)
        c = load_correct(run, a.candidate, stem, seeds)
        if b is None or c is None:
            continue
        (bc, bids), (cc, cids) = b, c
        n = min(len(bc), len(cc))
        bc, cc = bc[:n], cc[:n]
        if bids[:n] != cids[:n]:
            raise SystemExit(f"{bench}: baseline and candidate examples are not aligned")
        d = (cc - bc) * 100.0                      # percentage points, paired
        idx = rng.integers(0, n, (a.n_boot, n))
        bmeans = d[idx].mean(axis=1)
        boots.append(bmeans)
        base_score, cand_score = float(bc.mean()), float(cc.mean())
        per_bench[bench] = {
            "n_examples": int(n), "seeds": seeds,
            "baseline_score": base_score, "candidate_score": cand_score,
            "recovery": cand_score / base_score if base_score else float("nan"),
            "delta_pp": float(d.mean()),
            "delta_ci95_pp": [float(np.percentile(bmeans, 2.5)),
                              float(np.percentile(bmeans, 97.5))],
            "n_flipped_to_wrong": int(((bc == 1) & (cc == 0)).sum()),
            "n_flipped_to_right": int(((bc == 0) & (cc == 1)).sum()),
        }

    if not per_bench:
        raise SystemExit("no paired per-example outputs found")

    overall = np.mean(np.stack(boots, axis=0), axis=0)
    mean_delta = float(np.mean([v["delta_pp"] for v in per_bench.values()]))
    lo, hi = float(np.percentile(overall, 2.5)), float(np.percentile(overall, 97.5))
    recoveries = [v["recovery"] for v in per_bench.values()]
    mean_recovery = float(np.mean(recoveries))
    worst = min(per_bench.items(), key=lambda kv: kv[1]["recovery"])

    cond = {
        "mean_recovery_ge_0.990": {"value": mean_recovery, "pass": mean_recovery >= 0.990},
        "no_benchmark_below_0.970": {"value": worst[1]["recovery"], "benchmark": worst[0],
                                     "pass": worst[1]["recovery"] >= 0.970},
        "paired_bootstrap_lower_bound_ge_-1.0pp": {
            "value": lo, "pass": lo >= -1.0},
    }
    tl_pass = all(c["pass"] for c in cond.values())
    report = {
        "candidate": a.candidate, "baseline": a.baseline, "seeds": seeds,
        "n_boot": a.n_boot, "benchmarks": per_bench,
        "mean_recovery": mean_recovery,
        "mean_delta_pp": mean_delta,
        "mean_delta_ci95_pp": [lo, hi],
        "conditions": cond,
        "TL_pass": bool(tl_pass),
        "excluded_benchmarks": cand_row.get("benchmark_blockers", {}),
    }
    common.write_report(run, f"tl_gate_{a.candidate}.json", report)
    common.append_jsonl(os.path.join(run, "metrics_task.jsonl"),
                        {"label": f"{a.candidate}__tl_gate", "tl_gate": report,
                         "mean_scores": {}, "seeds": seeds,
                         "benchmark_blockers": cand_row.get("benchmark_blockers", {})})
    common.event(run, "tl_gate", "done", candidate=a.candidate, tl_pass=bool(tl_pass),
                 mean_recovery=round(mean_recovery, 5),
                 mean_delta_pp=round(mean_delta, 3), ci95_lo_pp=round(lo, 3))

    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
