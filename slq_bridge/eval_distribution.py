"""python -m slq_bridge.eval_distribution --candidate <dir> -- DL measurement.

Teacher-forces the same sequences through the BF16 base model and a quantized
candidate, and records EAR / KL / NLL / top-1 agreement with bootstrap CIs and a
per-domain breakdown. Appends one schema row per candidate to
metrics_distribution.jsonl; never overwrites.
"""
import argparse
import json
import os

import torch

from . import common, metrics, runner
from .quantize_gptq import load_candidate


def status_for(dl_pass, summary):
    if dl_pass:
        return "DL-pass"
    if summary["ear_full"] >= 0.97 and summary["kl_full"] <= 0.03:
        return "near-lossless"
    return "lossy"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher", default=common.BASE_MODEL)
    ap.add_argument("--candidate", required=True, help="models/<candidate_id> directory")
    ap.add_argument("--run", default=None)
    ap.add_argument("--split", default="distribution_valid")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--gate", default="dl", choices=["dl", "w8_sanity"])
    a = ap.parse_args()

    run = common.resolve_run(a.run)
    cand_dir = a.candidate if os.path.isabs(a.candidate) else os.path.join(run, a.candidate) \
        if a.candidate.startswith("models/") else os.path.join(run, "models", a.candidate)
    cid = os.path.basename(cand_dir.rstrip("/"))

    common.event(run, "eval_dist", "start", candidate=cid, split=a.split, gate=a.gate)
    tokens, domains = runner.load_split(run, a.split, limit=a.limit)

    teacher = common.load_model(a.teacher, seed=20260726)
    student = common.load_model(a.teacher, seed=20260726)
    meta = load_candidate(student, cand_dir)
    common.event(run, "eval_dist", "candidate loaded", candidate=cid,
                 tensors=len(meta["tensors"]), bits=meta["bits"],
                 vram_mb=common.peak_vram_mb())

    summ, acc = runner.compare(teacher, student, tokens, domains, run=run,
                               phase="eval_dist", label=cid, heartbeat_s=300)

    # `status` must always reflect the DL acceptance gate, whatever extra gate was
    # requested. Scoring a W8 candidate against the tighter sanity thresholds must
    # not relabel a DL-passing model as near-lossless.
    dl_pass, dl_detail = metrics.check_gate(summ, metrics.DL_GATE)
    gate = metrics.DL_GATE if a.gate == "dl" else metrics.W8_SANITY
    passed, detail = metrics.check_gate(summ, gate)
    bpp = meta["bpp"]
    row = {
        "candidate_id": cid,
        "base_model": a.teacher,
        "quantizer": f"gptq_asym_g{meta['group_size']}"
                     + ("_actorder" if meta.get("act_order") else ""),
        "nominal_quantized_bpp": bpp["nominal_quantized_bpp"],
        "effective_quantized_bpp": bpp["effective_quantized_bpp"],
        "effective_whole_model_bpp": bpp["effective_whole_model_bpp"],
        "serialized_bytes": bpp["serialized_bytes"],
        "embedding_policy": bpp["embedding_policy"],
        "group_size": meta["group_size"],
        "bits": meta["bits"],
        "damp_percent": meta.get("damp_percent"),
        "act_order": meta.get("act_order"),
        "calib_split": meta.get("calib_split"),
        "n_calib_sequences": meta.get("n_calib_sequences"),
        "eval_split": a.split,
        "n_eval_sequences": int(tokens.shape[0]),
        "ear_full": summ["ear_full"],
        "ear_top10": summ["ear_topk"],
        "kl_full": summ["kl_full"],
        "kl_top10": summ["kl_topk"],
        "teacher_top10_mass": summ["topk_mass"],
        "nll_teacher": summ["nll_teacher"],
        "nll_student": summ["nll_student"],
        "nll_ratio": summ["nll_ratio"],
        "ppl_teacher": summ["ppl_teacher"],
        "ppl_student": summ["ppl_student"],
        "top1_agreement": summ["top1_agree"],
        "disagree_margin": summ["disagree_margin"],
        "n_tokens": summ["n_tokens"],
        "ci": summ.get("ci"),
        "by_domain": summ.get("by_domain"),
        "gate_name": a.gate,
        "gate_detail": detail,
        "gate_pass": bool(passed),
        "dl_gate_detail": dl_detail,
        "dl_gate_pass": bool(dl_pass),
        "task_scores": {},
        "status": status_for(dl_pass, summ),
        "runtime_seconds": summ["runtime_seconds"],
        "peak_vram_mb": summ["peak_vram_mb"],
    }
    common.append_jsonl(os.path.join(run, "metrics_distribution.jsonl"), row)
    common.event(run, "eval_dist", "done", candidate=cid, status=row["status"],
                 gate_pass=bool(passed), dl_pass=bool(dl_pass), ear_full=round(summ["ear_full"], 6),
                 kl_full=round(summ["kl_full"], 6), nll_ratio=round(summ["nll_ratio"], 6),
                 top1=round(summ["top1_agree"], 6),
                 whole_bpp=round(bpp["effective_whole_model_bpp"], 4),
                 runtime_min=round(summ["runtime_seconds"] / 60, 1))
    print(json.dumps({k: row[k] for k in (
        "candidate_id", "bits", "effective_quantized_bpp", "effective_whole_model_bpp",
        "ear_full", "ear_top10", "kl_full", "nll_ratio", "top1_agreement",
        "gate_name", "gate_pass", "dl_gate_pass", "status")}, indent=2))


if __name__ == "__main__":
    main()
