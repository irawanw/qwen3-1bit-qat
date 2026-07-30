"""python -m slq_bridge.solve_allocation --budget <effective_bpp> -- Phase 3 step 2.

Integer program over per-group bitwidth choice, per the execution prompt:

    binary x[m,b] selects one bitwidth b for allocation group m

    sum_b x[m,b] = 1                                     for every group m
    sum_{m,b} params[m] * effective_bpp(b) * x[m,b] <= budget * sum_m params[m]
    predicted KL  = sum_{m,b} dKL[m,b] * x[m,b]  <= kl threshold      (optional)
    minimise predicted KL

Solved with `scipy.optimize.milp`. The prediction is advisory: every selected
allocation is materialized and measured before it is believed, and the systematic
prediction error is calibrated on the first materialized point (refit if the measured
KL differs from predicted by more than 20%).
"""
import argparse
import json
import os

import numpy as np
from scipy.optimize import milp, LinearConstraint, Bounds

from . import common
from .audit_model import effective_group_bpp


def rectify(sens, enable=True):
    """Remove physically impossible structure from the measured marginals.

    Two constraints hold by construction and are violated only by measurement noise:

      1. dKL(group, b) >= 0 -- dropping a group from 8 bits to b cannot *reduce*
         divergence from the teacher.
      2. dKL is non-increasing in b -- fewer bits cannot hurt less than more bits.

    Left uncorrected, the ILP minimises predicted KL by selecting exactly the groups
    whose marginal came out most negative, i.e. it spends the whole budget on noise.
    Measured on this run: at 2 bits, 8 of 112 groups had negative marginals summing to
    -0.1125, and the budget-6.0 allocation assigned exactly those 8 groups to 2 bits for
    a predicted KL of -0.1139. That is the failure this rectification removes.

    Applies a clamp at zero followed by an isotonic (running-max from low bits)
    projection, which is the closest monotone non-negative sequence to the measurement.
    """
    if not enable:
        return sens, {"applied": False}
    stats = {"applied": True, "clamped": 0, "monotonised": 0, "total": 0}
    for gkey, row in sens["groups"].items():
        bits = sorted(int(b) for b in row["by_bits"])
        vals = {}
        for b in bits:
            v = row["by_bits"][str(b)].get("delta_kl_mean")
            v = 0.0 if v is None else float(v)
            stats["total"] += 1
            if v < 0:
                stats["clamped"] += 1
                v = 0.0
            vals[b] = v
        # running max walking from the highest bitwidth down to the lowest
        running = 0.0
        for b in sorted(bits, reverse=True):
            if vals[b] < running:
                stats["monotonised"] += 1
                vals[b] = running
            running = vals[b]
        for b in bits:
            row["by_bits"][str(b)]["delta_kl_rectified"] = vals[b]
    return sens, stats


def load_sensitivity(run, permutations):
    p = os.path.join(run, "reports", f"sensitivity_p{permutations}.json")
    if not os.path.exists(p):
        raise SystemExit(f"missing {p}; run measure_sensitivity first")
    return json.load(open(p))


def solve(sens, budget_bpp, group_size=128, kl_cap=None, force_bits=None):
    """Returns (allocation dict, predicted KL, achieved bpp over quantized tensors)."""
    groups = sens["groups"]
    keys = sorted(groups)
    bits = sorted(int(b) for b in groups[keys[0]]["by_bits"])
    if 8 not in bits:
        bits = sorted(bits + [8])

    n_g, n_b = len(keys), len(bits)
    params = np.array([groups[k]["params"] for k in keys], dtype=float)
    total_params = params.sum()

    # cost vector: predicted marginal KL for (group, bit); 8 bits is the reference (0)
    c = np.zeros(n_g * n_b)
    bpp = np.zeros(n_g * n_b)
    for i, k in enumerate(keys):
        for j, b in enumerate(bits):
            idx = i * n_b + j
            if b == 8:
                c[idx] = 0.0
            else:
                cell = groups[k]["by_bits"].get(str(b), {})
                d = cell.get("delta_kl_rectified", cell.get("delta_kl_mean"))
                c[idx] = float(d) if d is not None else 1e3   # unmeasured -> discourage
            bpp[idx] = params[i] * effective_group_bpp(b, group_size)

    constraints = []
    # exactly one bitwidth per group
    A_one = np.zeros((n_g, n_g * n_b))
    for i in range(n_g):
        A_one[i, i * n_b:(i + 1) * n_b] = 1.0
    constraints.append(LinearConstraint(A_one, 1, 1))
    # budget over the quantized subset
    constraints.append(LinearConstraint(bpp.reshape(1, -1), -np.inf,
                                        budget_bpp * total_params))
    if kl_cap is not None:
        constraints.append(LinearConstraint(c.reshape(1, -1), -np.inf, kl_cap))
    if force_bits:
        # pin named groups (e.g. keep the most sensitive at 8 bits)
        A_f, lo, hi = [], [], []
        for k, b in force_bits.items():
            i = keys.index(k)
            j = bits.index(b)
            row = np.zeros(n_g * n_b)
            row[i * n_b + j] = 1.0
            A_f.append(row); lo.append(1); hi.append(1)
        constraints.append(LinearConstraint(np.array(A_f), lo, hi))

    res = milp(c=c, constraints=constraints, integrality=np.ones(n_g * n_b),
               bounds=Bounds(0, 1))
    if not res.success:
        return None, None, None

    x = res.x.reshape(n_g, n_b)
    alloc = {keys[i]: int(bits[int(np.argmax(x[i]))]) for i in range(n_g)}
    pred_kl = float(c.reshape(n_g, n_b)[np.arange(n_g), x.argmax(1)].sum())
    achieved = float(sum(params[i] * effective_group_bpp(alloc[keys[i]], group_size)
                         for i in range(n_g)) / total_params)
    return alloc, pred_kl, achieved


def alloc_hash(alloc):
    import hashlib
    s = json.dumps(alloc, sort_keys=True)
    return hashlib.sha256(s.encode()).hexdigest()[:16]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default=None)
    ap.add_argument("--permutations", type=int, default=8)
    ap.add_argument("--budget", type=float, nargs="+",
                    default=[6.0, 5.5, 5.0, 4.75, 4.5, 4.25, 4.0, 3.75, 3.5, 3.3])
    ap.add_argument("--group-size", type=int, default=128)
    ap.add_argument("--kl-cap", type=float, default=None)
    ap.add_argument("--no-rectify", action="store_true",
                    help="use raw marginals (reproduces the noise-exploiting solution)")
    ap.add_argument("--tag", default="")
    a = ap.parse_args()

    run = common.resolve_run(a.run)
    sens = load_sensitivity(run, a.permutations)
    sens, rect = rectify(sens, enable=not a.no_rectify)
    common.event(run, "allocation", "rectified marginals", **rect)
    common.event(run, "allocation", "start", budgets=a.budget,
                 permutations=a.permutations, n_groups=sens["n_groups"])

    out = []
    for budget in a.budget:
        alloc, pred_kl, achieved = solve(sens, budget, a.group_size, a.kl_cap)
        if alloc is None:
            common.event(run, "allocation", "infeasible", budget=budget)
            continue
        h = alloc_hash(alloc)
        dist = {}
        for b in sorted(set(alloc.values())):
            dist[str(b)] = sum(1 for v in alloc.values() if v == b)
        path = os.path.join(run, "allocations", f"alloc_b{budget:g}_{h}{a.tag}.json")
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w") as f:
            json.dump({"rectified": not a.no_rectify,
                       "budget_requested": budget, "effective_quantized_bpp": achieved,
                       "predicted_kl": pred_kl, "allocation_hash": h,
                       "bit_distribution": dist, "permutations": a.permutations,
                       "allocation": alloc}, f, indent=2, sort_keys=True)
        common.append_jsonl(os.path.join(run, "allocations.jsonl"), {
            "budget_requested": budget, "effective_quantized_bpp": achieved,
            "predicted_kl": pred_kl, "allocation_hash": h, "bit_distribution": dist,
            "permutations": a.permutations, "rectified": not a.no_rectify,
            "path": os.path.relpath(path, run)})
        common.event(run, "allocation", "solved", budget=budget,
                     achieved_bpp=round(achieved, 4), predicted_kl=round(pred_kl, 6),
                     bits=dist, hash=h)
        out.append((budget, achieved, pred_kl, dist))

    print(f"\n{'budget':>7} {'achieved':>9} {'pred KL':>10}  bit distribution")
    for b, ach, kl, dist in out:
        print(f"{b:7.2f} {ach:9.4f} {kl:10.3e}  {dist}")


if __name__ == "__main__":
    main()
