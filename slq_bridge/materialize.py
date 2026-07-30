"""python -m slq_bridge.materialize --allocation <file> -- Phase 3 step 3.

Builds a real mixed-precision candidate from an allocation: for every group, the
packed codes/scales/zeros of the chosen bitwidth are copied into a new candidate
directory, and the bpp accounting is recomputed from the actual bytes written.

The result is a normal candidate directory, so eval_distribution and eval_tasks work
on it unchanged.
"""
import argparse
import json
import os
import shutil

from . import common
from .sensitivity import load_groups


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default=None)
    ap.add_argument("--allocation", required=True)
    ap.add_argument("--name", default=None)
    ap.add_argument("--prefer-actorder", action="store_true", default=True)
    a = ap.parse_args()

    run = common.resolve_run(a.run)
    apath = a.allocation if os.path.isabs(a.allocation) else os.path.join(run, a.allocation)
    spec = json.load(open(apath))
    alloc = spec["allocation"]
    groups, audit = load_groups(run)

    cid = a.name or f"mixed_b{spec['budget_requested']:g}_{spec['allocation_hash']}"
    cand_dir = os.path.join(run, "models", cid)
    if os.path.exists(os.path.join(cand_dir, "meta.json")):
        raise SystemExit(f"{cid} already exists; refusing to overwrite prior evidence")
    os.makedirs(cand_dir, exist_ok=True)

    common.event(run, "materialize", "start", candidate=cid,
                 budget=spec["budget_requested"], groups=len(alloc))

    # locate a source candidate directory per bitwidth
    src = {}
    for b in sorted(set(alloc.values())):
        for c in ([f"w{b}_g128_asym_actorder", f"w{b}_g128_asym"] if a.prefer_actorder
                  else [f"w{b}_g128_asym", f"w{b}_g128_asym_actorder"]):
            p = os.path.join(run, "models", c, "meta.json")
            if os.path.exists(p):
                src[b] = {"dir": os.path.join(run, "models", c),
                          "meta": json.load(open(p))}
                break
        if b not in src:
            raise SystemExit(f"no materialized candidate for {b} bits")

    tensors = {}
    per_tensor_bits = {}
    for gkey, bits in sorted(alloc.items()):
        for tname in groups[gkey]:
            meta_t = src[bits]["meta"]["tensors"][tname]
            for suffix in ("codes", "scales", "zeros"):
                shutil.copyfile(os.path.join(src[bits]["dir"], f"{tname}.{suffix}.npy"),
                                os.path.join(cand_dir, f"{tname}.{suffix}.npy"))
            tensors[tname] = dict(meta_t)
            tensors[tname]["bits"] = bits
            per_tensor_bits[tname] = bits

    # bpp recomputed from the bytes actually written
    code_b = sum(t["code_bytes"] for t in tensors.values())
    scale_b = sum(t["scale_bytes"] for t in tensors.values())
    zero_b = sum(t["zero_bytes"] for t in tensors.values())
    q_params = sum(t["params"] for t in tensors.values())
    emb = audit["params_embedding_tied_head"]
    oth = audit["params_other_norms_biases"]
    uniq = audit["params_unique"]
    quant_bytes = code_b + scale_b + zero_b
    whole_bytes = quant_bytes + (emb + oth) * 2

    meta = {
        "candidate_id": cid,
        "mixed_precision": True,
        "allocation_hash": spec["allocation_hash"],
        "allocation_path": os.path.relpath(apath, run),
        "budget_requested": spec["budget_requested"],
        "predicted_kl": spec.get("predicted_kl"),
        "bit_distribution": spec.get("bit_distribution"),
        "per_tensor_bits": per_tensor_bits,
        "group_size": 128,
        # `bits` is the max present; per-tensor bits are authoritative for loading
        "bits": max(alloc.values()),
        "act_order": True,
        "calib_split": "gptq_calib",
        "base_model": common.BASE_MODEL,
        "tensors": tensors,
        "bpp": {
            "quantized_params": q_params,
            "nominal_quantized_bpp": float(sum(
                t["params"] * t["bits"] for t in tensors.values()) / q_params),
            "effective_quantized_bpp": 8.0 * quant_bytes / q_params,
            "effective_whole_model_bpp": 8.0 * whole_bytes / uniq,
            "serialized_bytes": int(whole_bytes),
            "code_bytes": code_b, "scale_bytes": scale_b, "zero_bytes": zero_b,
            "embedding_policy": "tied embedding/LM head kept BF16 (not quantized)",
            "coverage_note": f"{q_params:,} of {uniq:,} unique params quantized "
                             f"({100.0 * q_params / uniq:.2f}%)",
        },
        "env": common.env_info(),
    }
    with open(os.path.join(cand_dir, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2, sort_keys=True)

    common.append_jsonl(os.path.join(run, "quantization.jsonl"), {
        "candidate_id": cid, "mixed_precision": True,
        "allocation_hash": spec["allocation_hash"],
        "budget_requested": spec["budget_requested"],
        "bit_distribution": spec.get("bit_distribution"), **meta["bpp"]})
    common.event(run, "materialize", "done", candidate=cid,
                 nominal_bpp=round(meta["bpp"]["nominal_quantized_bpp"], 4),
                 effective_quantized_bpp=round(meta["bpp"]["effective_quantized_bpp"], 4),
                 effective_whole_model_bpp=round(meta["bpp"]["effective_whole_model_bpp"], 4),
                 serialized_mb=round(whole_bytes / 1e6, 1))
    print(json.dumps(meta["bpp"], indent=2))


if __name__ == "__main__":
    main()
