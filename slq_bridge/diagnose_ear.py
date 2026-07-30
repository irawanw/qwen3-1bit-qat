"""python -m slq_bridge.diagnose_ear --candidate <dir> -- is a low EAR the quantizer's fault?

Phase 0 established that this checkpoint amplifies a 9.4e-7 relative weight change
into a 1.24e-2 relative hidden-state change, so EAR saturates near 0.9967 for ANY
perturbation of a single mid-network tensor. That makes a bare EAR number ambiguous:
a candidate can look "degraded" purely because BF16 trajectories diverge.

This module removes the ambiguity with a matched control. It measures the candidate's
actual per-tensor weight error, then builds a BF16 model perturbed by RANDOM noise of
exactly the same per-tensor Frobenius norm, and evaluates both on the same sequences.

  * candidate EAR ~ matched-noise EAR  -> the number reflects perturbation MAGNITUDE,
    not quantizer quality; judge the candidate on KL/NLL and on the noise-relative delta.
  * candidate EAR >> matched-noise EAR -> GPTQ's error compensation is doing real work.
  * candidate EAR << matched-noise EAR -> the quantizer is structurally worse than
    noise, which would indicate a bug.
"""
import argparse
import json
import os

import torch

from . import common, metrics, runner
from .quantize_gptq import load_candidate


@torch.no_grad()
def matched_noise(model, ref_state, deltas, seed=20260726):
    """Perturb each quantized tensor with random noise of the recorded Frobenius norm."""
    params = dict(model.named_parameters())
    for tname, target_norm in deltas.items():
        p = params[f"{tname}.weight"]
        w = ref_state[tname].to(p.device)
        g = torch.Generator(device=p.device).manual_seed(seed + hash(tname) % 10000)
        n = torch.randn(w.shape, generator=g, device=p.device, dtype=torch.float32)
        n = n / n.norm() * target_norm
        p.data.copy_((w.float() + n).to(p.dtype))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher", default=common.BASE_MODEL)
    ap.add_argument("--candidate", required=True)
    ap.add_argument("--run", default=None)
    ap.add_argument("--split", default="distribution_valid")
    ap.add_argument("--limit", type=int, default=64)
    a = ap.parse_args()

    run = common.resolve_run(a.run)
    cand_dir = os.path.join(run, "models", os.path.basename(a.candidate.rstrip("/")))
    cid = os.path.basename(cand_dir)
    common.event(run, "diagnose", "start", candidate=cid, split=a.split, limit=a.limit)

    tokens, domains = runner.load_split(run, a.split, limit=a.limit)
    teacher = common.load_model(a.teacher, seed=20260726)
    student = common.load_model(a.teacher, seed=20260726)

    ref = {t: dict(student.named_parameters())[f"{t}.weight"].detach().clone()
           for t in json.load(open(os.path.join(cand_dir, "meta.json")))["tensors"]}
    load_candidate(student, cand_dir)

    # per-tensor weight error actually introduced by quantization
    deltas, rel = {}, {}
    sp = dict(student.named_parameters())
    for t, w0 in ref.items():
        d = (sp[f"{t}.weight"].data.float() - w0.float())
        deltas[t] = d.norm().item()
        rel[t] = deltas[t] / w0.float().norm().item()
    mean_rel = sum(rel.values()) / len(rel)

    q_summ, _ = runner.compare(teacher, student, tokens, domains, run=run,
                               phase="diagnose", label=f"{cid}_quant", heartbeat_s=300)

    matched_noise(student, ref, deltas)
    n_summ, _ = runner.compare(teacher, student, tokens, domains, run=run,
                               phase="diagnose", label=f"{cid}_matched_noise", heartbeat_s=300)

    verdict = ("quantizer beats matched random noise"
               if q_summ["ear_full"] > n_summ["ear_full"] + 1e-4 else
               "quantizer indistinguishable from matched random noise"
               if abs(q_summ["ear_full"] - n_summ["ear_full"]) <= 1e-4 else
               "quantizer WORSE than matched random noise -- investigate")

    report = {
        "candidate_id": cid, "split": a.split, "n_sequences": int(tokens.shape[0]),
        "mean_relative_weight_error": mean_rel,
        "max_relative_weight_error": max(rel.values()),
        "worst_tensors": sorted(rel.items(), key=lambda kv: -kv[1])[:8],
        "quantized": {k: q_summ[k] for k in ("ear_full", "ear_topk", "kl_full",
                                             "nll_ratio", "top1_agree")},
        "matched_noise": {k: n_summ[k] for k in ("ear_full", "ear_topk", "kl_full",
                                                 "nll_ratio", "top1_agree")},
        "ear_advantage_over_noise": q_summ["ear_full"] - n_summ["ear_full"],
        "kl_advantage_over_noise": n_summ["kl_full"] - q_summ["kl_full"],
        "verdict": verdict,
    }
    common.write_report(run, f"diagnose_ear_{cid}.json", report)
    common.append_jsonl(os.path.join(run, "metrics_distribution.jsonl"),
                        {"test": "matched_noise_control", **report})
    common.event(run, "diagnose", "done", candidate=cid, verdict=verdict,
                 quant_ear=round(q_summ["ear_full"], 6),
                 noise_ear=round(n_summ["ear_full"], 6),
                 quant_kl=round(q_summ["kl_full"], 6),
                 noise_kl=round(n_summ["kl_full"], 6),
                 mean_rel_werr=round(mean_rel, 6))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
