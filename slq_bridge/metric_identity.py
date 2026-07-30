"""python -m slq_bridge.metric_identity -- Phase 0 gate.

Test A (identity): BF16 vs BF16 from two independent loads. EAR must be ~1.0,
KL < 1e-6, top-1 agreement 100%, NLL ratio ~1.0. If this fails, nothing measured
downstream can be trusted.

Test B (monotonicity): inject Gaussian noise of increasing sigma into one
middle-layer tensor and confirm EAR falls and KL rises monotonically. This is what
catches normalization, masking, top-K and prompt-boundary bugs.

Test B has a measured resolution limit that the sweep is designed around. Any
change to a weight -- even a single ULP -- makes the two BF16 forward passes
diverge in their low activation bits, and that divergence is amplified by every
remaining layer. So there is a noise FLOOR below which larger perturbations are
indistinguishable from tiny ones: perturbing layer 14 by a relative 3e-5 and by
1e-2 both land at KL ~5e-4. The floor scales with remaining depth (measured:
KL ~8e-4 at layer 2, ~5e-4 at layer 14, ~5e-5 at layer 27), which is what an
amplification explanation predicts and a metric bug would not.

Monotonicity is therefore required in the signal region (above 2x the measured
floor), and the floor itself is recorded because it bounds the resolution of
every downstream distribution measurement.

Exits non-zero if either test fails. Do not quantize until this passes.
"""
import argparse
import json
import os

import torch

from . import common, runner

FLOOR_SIGMA = 1e-5              # ~1 ULP flips: measures the BF16 comparison floor
SIGNAL_SIGMAS = (0.03, 0.1, 0.3, 1.0)   # above the floor at a middle layer
LATE_SIGMAS = (1e-3, 1e-2, 1e-1)        # low floor at the last layer -> fine-grained check
LATE_LAYER = 27


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=common.BASE_MODEL)
    ap.add_argument("--run", default=None)
    ap.add_argument("--split", default="distribution_valid")
    ap.add_argument("--n-identity", type=int, default=64)
    ap.add_argument("--n-noise", type=int, default=16)
    ap.add_argument("--noise-layer", type=int, default=14)
    ap.add_argument("--noise-tensor", default="mlp.down_proj")
    a = ap.parse_args()

    run = common.resolve_run(a.run)
    out_path = os.path.join(run, "metrics_distribution.jsonl")
    common.event(run, "phase0", "start", split=a.split, n_identity=a.n_identity,
                 n_noise=a.n_noise, env=common.env_info())

    tokens, domains = runner.load_split(run, a.split, limit=max(a.n_identity, a.n_noise))

    # ---------------------------------------------------------------- Test A
    teacher = common.load_model(a.model, seed=20260726)
    student = common.load_model(a.model, seed=20260727)   # independent load, different seed
    common.event(run, "phase0", "two independent BF16 loads resident",
                 vram_mb=common.peak_vram_mb())

    summ, _ = runner.compare(teacher, student, tokens[:a.n_identity], domains[:a.n_identity],
                             run=run, phase="phase0", label="identity", heartbeat_s=120)
    identity_pass = (summ["ear_full"] >= 1.0 - 1e-6 and summ["kl_full"] < 1e-6
                     and summ["top1_agree"] >= 1.0 - 1e-9
                     and abs(summ["nll_ratio"] - 1.0) < 1e-6)
    row = {"test": "identity_bf16_vs_bf16", "candidate_id": "bf16_selfcheck",
           "split": a.split, "n_sequences": a.n_identity, "pass": bool(identity_pass), **summ}
    common.append_jsonl(out_path, row)
    common.event(run, "phase0", "identity result", passed=bool(identity_pass),
                 ear_full=summ["ear_full"], kl_full=summ["kl_full"],
                 top1=summ["top1_agree"], nll_ratio=summ["nll_ratio"])

    # ---------------------------------------------------------------- Test B
    params = dict(student.named_parameters())

    def sweep(tname, sigmas, tag):
        target = params[tname]
        clean = target.detach().clone()
        w_std = clean.float().std().item()
        rows = []
        for sigma in sigmas:
            g = torch.Generator(device=target.device).manual_seed(20260726)
            noise = torch.randn(clean.shape, generator=g, device=target.device,
                                dtype=torch.float32) * (sigma * w_std)
            target.copy_(clean.float() + noise)
            rel = ((target.float() - clean.float()).norm() / clean.float().norm()).item()
            s, _ = runner.compare(teacher, student, tokens[:a.n_noise], domains[:a.n_noise],
                                  run=run, phase="phase0", label=f"{tag}_{sigma:g}",
                                  heartbeat_s=120)
            r = {"test": "noise_monotonicity", "candidate_id": f"bf16_{tag}_{sigma:g}",
                 "tensor": tname, "sigma_rel": sigma, "rel_weight_delta": rel,
                 "split": a.split, "n_sequences": a.n_noise, **s}
            rows.append(r)
            common.append_jsonl(out_path, r)
            common.event(run, "phase0", "noise point", tag=tag, sigma=sigma,
                         rel_weight_delta=round(rel, 8),
                         ear_full=round(s["ear_full"], 6), kl_full=round(s["kl_full"], 8))
        target.copy_(clean)
        return rows

    mid_name = f"model.layers.{a.noise_layer}.{a.noise_tensor}.weight"
    late_name = f"model.layers.{LATE_LAYER}.{a.noise_tensor}.weight"

    floor_rows = sweep(mid_name, (FLOOR_SIGMA,), "floor")
    floor_kl, floor_ear = floor_rows[0]["kl_full"], floor_rows[0]["ear_full"]
    mid_rows = sweep(mid_name, SIGNAL_SIGMAS, "mid")
    late_rows = sweep(late_name, LATE_SIGMAS, "late")

    def monotone(rows):
        e = [r["ear_full"] for r in rows]
        k = [r["kl_full"] for r in rows]
        return (all(e[i] > e[i + 1] for i in range(len(e) - 1))
                and all(k[i] < k[i + 1] for i in range(len(k) - 1)))

    mid_mono = monotone(mid_rows)
    late_mono = monotone(late_rows)
    # The sweep must escape the floor, not start above it: the smallest sigmas
    # legitimately sit in the transition region.
    n_above_floor = sum(1 for r in mid_rows if r["kl_full"] > 2 * floor_kl)
    signal_above_floor = mid_rows[-1]["kl_full"] > 10 * floor_kl and n_above_floor >= 2
    saturates = mid_rows[-1]["ear_full"] < 0.97
    mono_pass = bool(mid_mono and late_mono and signal_above_floor and saturates)
    common.event(run, "phase0", "monotonicity result", passed=mono_pass,
                 mid_monotone=mid_mono, late_monotone=late_mono,
                 floor_kl=round(floor_kl, 8), floor_ear=round(floor_ear, 6),
                 mid_kl=[round(r["kl_full"], 8) for r in mid_rows],
                 late_kl=[round(r["kl_full"], 8) for r in late_rows])

    report = {
        "identity": {"pass": bool(identity_pass),
                     "ear_full": summ["ear_full"], "ear_topk": summ["ear_topk"],
                     "kl_full": summ["kl_full"], "kl_topk": summ["kl_topk"],
                     "top1_agree": summ["top1_agree"], "nll_ratio": summ["nll_ratio"],
                     "nll_teacher": summ["nll_teacher"], "n_tokens": summ["n_tokens"],
                     "n_sequences": a.n_identity,
                     "thresholds": {"ear_full": ">= 1-1e-6", "kl_full": "< 1e-6",
                                    "top1_agree": "== 1.0", "nll_ratio": "|x-1| < 1e-6"}},
        "monotonicity": {
            "pass": mono_pass,
            "mid_tensor": mid_name, "late_tensor": late_name,
            "mid_monotone": mid_mono, "late_monotone": late_mono,
            "signal_above_floor": bool(signal_above_floor), "saturates": bool(saturates),
            "n_signal_points_above_2x_floor": n_above_floor,
            "curves": {tag: [{k: r[k] for k in ("sigma_rel", "rel_weight_delta", "ear_full",
                                                "kl_full", "top1_agree", "nll_ratio")}
                             for r in rows]
                       for tag, rows in (("floor", floor_rows), ("mid", mid_rows),
                                         ("late", late_rows))},
        },
        "bf16_comparison_floor": {
            "description": "any weight change makes two BF16 passes diverge in low "
                           "activation bits; that divergence is amplified by the "
                           "remaining layers and bounds measurement resolution",
            "probe_sigma_rel": FLOOR_SIGMA,
            "probe_tensor": mid_name,
            "floor_kl_full": floor_kl,
            "floor_ear_full": floor_ear,
            "dl_gate_headroom_kl": f"gate 0.010 is {0.010 / floor_kl:.0f}x the floor"
                                   if floor_kl > 0 else "n/a",
        },
        "phase0_pass": bool(identity_pass and mono_pass),
        "env": common.env_info(),
    }
    common.write_report(run, "phase0_metric_identity.json", report)
    print(json.dumps(report, indent=2))
    if not report["phase0_pass"]:
        raise SystemExit("PHASE 0 FAILED -- do not quantize until the metric harness is correct")
    common.event(run, "phase0", "PASS")


if __name__ == "__main__":
    main()
