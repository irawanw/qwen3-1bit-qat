"""python -m slq_bridge.scaling_summary -- fit the compute-vs-quality curve.

The point of the scaling study is not the models it produces; it is the EXPONENT. If
quality improves as budget^k with a healthy k, then whoever has more hardware (or a larger
backbone) can extrapolate this recipe. If k ~ 0, the method has a ceiling and no amount of
compute reaches the reference -- which is worth knowing before anyone spends a month.

Reference bar (1-bit Bonsai 1.7B whitepaper, PrismML, March 2026):
    0.24 GB, average score 49.60 over MMLU-Redux/MuSR/GSM8K/HumanEval+/IFEval/BFCLv3
    against Qwen3-1.7B FP16 at 3.44 GB / 66.57  ->  74.5% retention, GSM8K 66.3
So the target is NOT near-lossless. It is ~75% retention at 14x compression.
"""
import json
import math
import os
import re
import sys

from . import common

REF = {"bonsai_1p7b_avg": 49.60, "qwen3_1p7b_avg": 66.57, "bonsai_gsm8k": 66.3,
       "retention": 49.60 / 66.57}
BASE = {"gsm8k": 0.8046, "arc_challenge": 0.7875}   # this project's measured BF16 baseline


def tokens_for(label):
    """t6h -> 6 * 3600 * 970 measured tok/s. The 40M run is the ~12h point."""
    m = re.match(r"t(\d+)h$", label)
    if m:
        return int(m.group(1)) * 3600 * 970
    if label == "t40M":
        return 40_000_000
    if label == "pilot20M":
        return 20_594_818
    return None


def collect(run):
    dist = {}
    p = os.path.join(run, "metrics_distribution.jsonl")
    for line in open(p):
        r = json.loads(line)
        cid = str(r.get("candidate_id", ""))
        if cid.startswith("binary_") and cid.endswith("_c20"):
            dist[cid[len("binary_"):-len("_c20")]] = r
    task = {}
    p = os.path.join(run, "metrics_task.jsonl")
    if os.path.exists(p):
        for line in open(p):
            r = json.loads(line)
            if r.get("label"):
                task[r["label"]] = r
    return dist, task


def score_of(t):
    """mean of whatever task scores are present, as a fraction of the BF16 baseline."""
    s = t.get("scores") or {}
    if not s:
        for seed in (t.get("per_seed") or {}).values():
            s = seed
            break
    vals = []
    for k, base in BASE.items():
        v = s.get(k)
        if isinstance(v, dict):
            v = v.get("score")
        if v is not None:
            vals.append(v / base)
    return (sum(vals) / len(vals)) if vals else None


def main():
    run = common.resolve_run(None)
    dist, task = collect(run)
    rows = []
    for label, d in dist.items():
        tok = tokens_for(label)
        if tok is None:
            continue
        rows.append({"label": label, "tokens": tok, "kl": d["kl_full"], "ear": d["ear_full"],
                     "nll_ratio": d["nll_ratio"], "by_domain": d.get("by_domain") or {},
                     "recovery": score_of(task[label]) if label in task else None})
    rows.sort(key=lambda r: r["tokens"])
    if not rows:
        print("no scaling points yet"); return

    print(f"{'point':>10} {'tokens':>10} {'EAR':>8} {'KL':>8} {'NLLr':>7} {'task rec.':>10}")
    for r in rows:
        rec = f"{100*r['recovery']:9.1f}%" if r["recovery"] is not None else "         -"
        print(f"{r['label']:>10} {r['tokens']/1e6:9.1f}M {r['ear']:8.4f} {r['kl']:8.3f} "
              f"{r['nll_ratio']:7.3f} {rec}")

    fit = {}
    usable = [r for r in rows if r["kl"] > 0]
    if len(usable) >= 3:
        xs = [math.log(r["tokens"]) for r in usable]
        ys = [math.log(r["kl"]) for r in usable]
        n = len(xs); mx = sum(xs)/n; my = sum(ys)/n
        k = sum((x-mx)*(y-my) for x, y in zip(xs, ys)) / sum((x-mx)**2 for x in xs)
        a = math.exp(my - k*mx)
        ss = sum((y-my)**2 for y in ys)
        rss = sum((y - (math.log(a)+k*x))**2 for x, y in zip(xs, ys))
        fit = {"a": a, "k": k, "r2": 1 - rss/ss if ss else None, "n_points": n}
        print(f"\nfit: kl = {a:.3g} * tokens^{k:.4f}   (R^2 = {fit['r2']:.4f}, {n} points)")
        if k >= -0.02:
            print("  -> FLAT. More compute does not help; the method has a ceiling.")
        else:
            print(f"  -> each 10x of compute cuts KL by {100*(1-10**k):.1f}%")
            for target, lbl in ((1.0, "kl 1.0"), (0.3, "kl 0.3"), (0.1, "kl 0.1")):
                need = (target/a) ** (1/k)
                print(f"     {lbl:8s} needs {need/1e6:12,.0f}M tokens "
                      f"= {need/970/3600/24:8.1f} GPU-days at 970 tok/s")

    print("\nper-domain damage repaired (the corpus test; `general` was uncovered in v5):")
    cold = dist.get("damage")
    if cold:
        doms = sorted(cold["by_domain"])
        print("  " + f"{'point':>10} " + " ".join(f"{d[:9]:>9}" for d in doms))
        for r in rows:
            if not r["by_domain"]:
                continue
            cells = []
            for d in doms:
                c = cold["by_domain"][d]["kl_full"]; v = r["by_domain"].get(d, {}).get("kl_full")
                cells.append(f"{100*(c-v)/c:8.1f}%" if v is not None else "        -")
            print("  " + f"{r['label']:>10} " + " ".join(cells))

    common.write_report(run, "scaling_study.json",
                        {"reference": REF, "bf16_baseline": BASE, "points": rows, "fit": fit})
    print(f"\nreference bar: Bonsai 1.7B avg {REF['bonsai_1p7b_avg']} vs Qwen3 1.7B "
          f"{REF['qwen3_1p7b_avg']} = {100*REF['retention']:.1f}% retention (NOT near-lossless)")


if __name__ == "__main__":
    main()
