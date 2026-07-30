"""python -m slq_bridge.check_convergence -- is the sensitivity estimate stable?

The execution prompt's rule: 8 permutations, then 16, and 32 only if the estimate is
unstable. Stable means at least 90% of layer-group bit assignments stay identical
between the two runs, and the metric estimates rank top candidates consistently
(Spearman >= 0.90 on the top and bottom sensitivity quartiles).
"""
import argparse
import json
import os

import numpy as np

from . import common
from .sensitivity import spearman
from .solve_allocation import solve


def marginals(sens, bit):
    keys = sorted(sens["groups"])
    return keys, np.array([sens["groups"][k]["by_bits"][str(bit)]["delta_kl_mean"] or 0.0
                           for k in keys])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default=None)
    ap.add_argument("--a", type=int, default=8)
    ap.add_argument("--b", type=int, default=16)
    ap.add_argument("--budget", type=float, default=4.5,
                    help="probe budget for the allocation-stability check")
    a = ap.parse_args()

    run = common.resolve_run(a.run)
    pa = os.path.join(run, "reports", f"sensitivity_p{a.a}.json")
    pb = os.path.join(run, "reports", f"sensitivity_p{a.b}.json")
    for p in (pa, pb):
        if not os.path.exists(p):
            raise SystemExit(f"missing {p}")
    A, B = json.load(open(pa)), json.load(open(pb))

    bits = sorted(int(x) for x in A["groups"][sorted(A["groups"])[0]]["by_bits"])
    per_bit = {}
    for bit in bits:
        keys, va = marginals(A, bit)
        _, vb = marginals(B, bit)
        rho = spearman(va, vb)
        # quartile-restricted correlation: the tails are what the allocator uses
        order = np.argsort(vb)
        q = max(1, len(order) // 4)
        tail = np.concatenate([order[:q], order[-q:]])
        rho_tail = spearman(va[tail], vb[tail])
        per_bit[str(bit)] = {"spearman_all": rho, "spearman_quartiles": rho_tail}

    alloc_a, _, _ = solve(A, a.budget)
    alloc_b, _, _ = solve(B, a.budget)
    same = sum(1 for k in alloc_a if alloc_a[k] == alloc_b[k])
    frac_same = same / len(alloc_a)

    min_rho = min(v["spearman_quartiles"] for v in per_bit.values())
    stable = bool(frac_same >= 0.90 and min_rho >= 0.90)
    report = {
        "permutations_compared": [a.a, a.b],
        "probe_budget": a.budget,
        "per_bit": per_bit,
        "min_quartile_spearman": min_rho,
        "allocation_agreement": frac_same,
        "n_groups": len(alloc_a),
        "stable": stable,
        "rule": "stable if >=90% of group assignments agree AND quartile Spearman >=0.90",
        "recommendation": "16 permutations sufficient" if stable
                          else "escalate to 32 permutations",
    }
    common.write_report(run, "sensitivity_convergence.json", report)
    common.event(run, "sensitivity", "convergence check", stable=stable,
                 allocation_agreement=round(frac_same, 4),
                 min_quartile_spearman=round(min_rho, 4))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
