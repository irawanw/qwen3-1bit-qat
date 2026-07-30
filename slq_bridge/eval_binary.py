"""python -m slq_bridge.eval_binary --ckpt <qat ckpt> --phase <c> -- DL measurement
for a progressive-binarization QAT model.

Same harness, gates and frozen splits as eval_distribution.py; the only difference is
how the student is built. Instead of loading a saved GPTQ candidate, it converts the
base model with binary_qat and (optionally) loads a QAT checkpoint, then bakes the
current phase into plain BF16 layers -- numerically identical to the QAT forward (which
already casts the effective weight to the activation dtype), but 3.4 GB instead of 6.9 GB
of FP32 latents and no re-binarizing per token.

The recipe requires distribution metrics every phase, so this is the per-phase probe for
Stage C as well as a standalone measurement tool.

Rows land in metrics_distribution.jsonl with candidate_id "binary_<tag>_c<phase>".
"""
import argparse
import json
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import binary_qat as bq

from . import common, metrics, runner
from .eval_distribution import status_for


def build_student(base_model, ckpt=None, phase=None, phases=bq.N_PHASES, only_layers=None,
                  include_embeddings=True, dev="cuda:0", seed=20260726):
    """Base model -> binary QAT -> (checkpoint) -> phase -> baked BF16."""
    model = common.load_model(base_model, seed=seed)
    model = model.to(dev)
    model = bq.convert_to_progressive_binary(
        model, latent_dtype=torch.float32, n_phases=phases,
        only_layers=only_layers, include_embeddings=include_embeddings, verbose=False)
    bq.retie_shared(model)
    loaded = 0
    if ckpt:
        ck = torch.load(ckpt, map_location="cpu")
        own = dict(model.named_parameters())
        missing = [k for k in ck["model"] if k not in own]
        if missing:
            raise SystemExit(f"checkpoint has {len(missing)} params this model lacks, "
                             f"e.g. {missing[:3]} -- conversion options do not match the run")
        for k, v in ck["model"].items():
            own[k].data.copy_(v.to(own[k].dtype))
            loaded += 1
    if phase is not None:
        bq.set_progressive_phase(model, phase)
    acc = bq.binary_accounting(model)
    stats = bq.binary_stats(model, max_modules=8)
    model = bq.bake_for_inference(model, dtype=torch.bfloat16)
    model.eval()
    model.config.use_cache = False
    return model, acc, stats, loaded


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher", default=common.BASE_MODEL)
    ap.add_argument("--ckpt", default=None, help="QAT checkpoint; omit for the untrained model")
    ap.add_argument("--phase", type=float, required=True,
                    help="schedule position; 0 = identity, --phases = hard Q1_0_g128")
    ap.add_argument("--phases", type=int, default=bq.N_PHASES)
    ap.add_argument("--only-layers", default=None, help="comma list, or omit for all")
    ap.add_argument("--no-embeddings", action="store_true")
    ap.add_argument("--tag", default="untrained", help="label for candidate_id")
    ap.add_argument("--run", default=None)
    ap.add_argument("--split", default="distribution_valid")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--per-domain", type=int, default=None,
                    help="cap sequences per domain -- keeps a subsample balanced, which "
                         "plain --limit does not")
    ap.add_argument("--dev", default="cuda:0")
    a = ap.parse_args()

    run = common.resolve_run(a.run)
    only = None if not a.only_layers else {int(x) for x in a.only_layers.split(",") if x.strip()}
    cid = f"binary_{a.tag}_c{a.phase:g}"

    # `phase` is common.event's own positional (the pipeline stage), so the schedule
    # position goes in under a different key
    common.event(run, "eval_binary", "start", candidate=cid, split=a.split,
                 sched_phase=a.phase, ckpt=a.ckpt or "none")
    tokens, domains = runner.load_split(run, a.split, limit=a.limit)
    if a.per_domain:
        keep, seen = [], {}
        for i, d in enumerate(domains):
            if seen.get(d, 0) < a.per_domain:
                seen[d] = seen.get(d, 0) + 1
                keep.append(i)
        tokens = tokens[keep]
        domains = [domains[i] for i in keep]
        print(f"[eval_binary] balanced subsample: {len(keep)} seqs, {seen}", flush=True)

    teacher = common.load_model(a.teacher, seed=20260726).to(a.dev)
    teacher.eval()
    teacher.config.use_cache = False
    student, acc, stats, n_loaded = build_student(
        a.teacher, ckpt=a.ckpt, phase=a.phase, phases=a.phases, only_layers=only,
        include_embeddings=not a.no_embeddings, dev=a.dev)
    common.event(run, "eval_binary", "student built", candidate=cid, params_loaded=n_loaded,
                 dist_to_hard=round(stats["dist_to_hard"], 6), vram_mb=common.peak_vram_mb())

    summ, _ = runner.compare(teacher, student, tokens, domains, run=run,
                             phase="eval_binary", label=cid, heartbeat_s=300)

    dl_pass, dl_detail = metrics.check_gate(summ, metrics.DL_GATE)
    row = {
        "candidate_id": cid,
        "base_model": a.teacher,
        "quantizer": f"binary_progressive_g{bq.G}",
        "phase": a.phase,
        "n_phases": a.phases,
        "temperature": bq.phase_temperature(a.phase, a.phases),
        "is_hard": a.phase >= a.phases,
        "dist_to_hard": stats["dist_to_hard"],
        "ckpt": a.ckpt,
        "params_loaded": n_loaded,
        "only_layers": sorted(only) if only else "all",
        "embeddings_binarized": not a.no_embeddings,
        "nominal_quantized_bpp": 1.0,
        "effective_quantized_bpp": acc["quantized_bpp"],
        "effective_whole_model_bpp": acc["whole_model_bpp"],
        "serialized_bytes": acc["bytes"],
        "binarized_params": acc["binarized_params"],
        "embedding_policy": "binarized_tied" if not a.no_embeddings else "bf16",
        "group_size": bq.G,
        "bits": 1,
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
        "gate_name": "dl",
        "gate_detail": dl_detail,
        "gate_pass": bool(dl_pass),
        "dl_gate_detail": dl_detail,
        "dl_gate_pass": bool(dl_pass),
        "task_scores": {},
        "status": status_for(dl_pass, summ),
        "runtime_seconds": summ["runtime_seconds"],
        "peak_vram_mb": summ["peak_vram_mb"],
    }
    common.append_jsonl(os.path.join(run, "metrics_distribution.jsonl"), row)
    common.event(run, "eval_binary", "done", candidate=cid, status=row["status"],
                 ear_full=round(summ["ear_full"], 6), kl_full=round(summ["kl_full"], 6),
                 nll_ratio=round(summ["nll_ratio"], 6),
                 runtime_min=round(summ["runtime_seconds"] / 60, 1))
    print(json.dumps({k: row[k] for k in (
        "candidate_id", "phase", "temperature", "dist_to_hard", "effective_whole_model_bpp",
        "ear_full", "kl_full", "nll_ratio", "top1_agreement", "status")}, indent=2))
    print("\nby domain:")
    for d, v in sorted((summ.get("by_domain") or {}).items()):
        print(f"  {d:10s} ear {v['ear_full']:.5f}  kl {v['kl_full']:.6f}  "
              f"n_tok {v.get('n_tokens', 0):,}")


if __name__ == "__main__":
    main()
