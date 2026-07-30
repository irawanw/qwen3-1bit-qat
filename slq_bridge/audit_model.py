"""python -m slq_bridge.audit_model -- inventory of what is quantizable and what it costs.

Writes reports/model_audit.json: parameter accounting, allocation groups, and the
bpp cross-check table. No GPU needed.
"""
import argparse
import json
import os

import torch

from . import common


def effective_group_bpp(bits, group_size=128, scale_bits=16, zero_bits=None):
    """Asymmetric integer: code bits plus one FP16 scale and one zero point per group."""
    zero_bits = bits if zero_bits is None else zero_bits
    return bits + (scale_bits + zero_bits) / group_size


def audit(model_path, group_size=128):
    from safetensors import safe_open
    index = json.load(open(os.path.join(model_path, "model.safetensors.index.json")))
    weight_map = index["weight_map"]
    shapes = {}
    for name, shard in weight_map.items():
        with safe_open(os.path.join(model_path, shard), framework="pt") as f:
            shapes[name] = tuple(f.get_slice(name).get_shape())

    cfg = json.load(open(os.path.join(model_path, "config.json")))
    tied = cfg.get("tie_word_embeddings", False)

    def numel(s):
        n = 1
        for d in s:
            n *= d
        return n

    # This export materializes lm_head.weight even though tie_word_embeddings=true;
    # the two tensors are bitwise identical (verified), so the tied pair counts once
    # towards unique parameters while the file still carries both copies.
    lin, emb, other = {}, {}, {}
    for name, s in shapes.items():
        n = numel(s)
        if "embed_tokens" in name or name == "lm_head.weight":
            emb[name] = n
        elif ".layers." in name and name.endswith(".weight") and len(s) == 2:
            lin[name] = n
        else:
            other[name] = n
    dup_head = tied and "lm_head.weight" in emb and "model.embed_tokens.weight" in emb
    emb_unique = numel(shapes["model.embed_tokens.weight"]) if dup_head else sum(emb.values())

    groups = {}
    for name in lin:
        layer, g = common.group_of(name.rsplit(".weight", 1)[0])
        groups.setdefault((layer, g), []).append(name)

    n_lin = sum(lin.values())
    n_emb = emb_unique
    n_other = sum(other.values())
    n_unique = n_lin + n_emb + n_other
    serialized_bytes = sum(os.path.getsize(os.path.join(model_path, p))
                           for p in sorted(set(weight_map.values())))

    ladder = {}
    for b in (8, 6, 5, 4, 3, 2):
        ebpp = effective_group_bpp(b, group_size)
        whole = (n_lin * ebpp + n_emb * 16 + n_other * 16) / n_unique
        ladder[f"W{b}"] = {"nominal_quantized_bpp": float(b),
                           "effective_quantized_bpp": round(ebpp, 6),
                           "effective_whole_model_bpp_emb_fp16": round(whole, 4)}

    return {
        "model_path": model_path,
        "config": cfg,
        "tie_word_embeddings": tied,
        "lm_head_duplicated_on_disk": bool(dup_head),
        "serialized_bytes_base_model": serialized_bytes,
        "params_unique": n_unique,
        "params_transformer_linear": n_lin,
        "params_embedding_tied_head": n_emb,
        "params_other_norms_biases": n_other,
        "frac_transformer_linear": round(n_lin / n_unique, 6),
        "frac_embedding": round(n_emb / n_unique, 6),
        "n_transformer_linears": len(lin),
        "n_allocation_groups": len(groups),
        "allocation_groups": {f"L{l:02d}.{g}": {"tensors": sorted(v),
                                                "params": sum(lin[t] for t in v)}
                              for (l, g), v in sorted(groups.items())},
        "group_size": group_size,
        "bpp_ladder": ladder,
        "shard_sha256": {os.path.basename(p): common.sha256_file(os.path.join(model_path, p))
                         for p in sorted(set(weight_map.values()))},
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=common.BASE_MODEL)
    ap.add_argument("--run", default=None)
    ap.add_argument("--group-size", type=int, default=128)
    a = ap.parse_args()

    run = common.resolve_run(a.run) if (a.run or common.latest_run_dir()) else common.new_run_dir()
    rep = audit(a.model, a.group_size)
    out = os.path.join(run, "reports", "model_audit.json")
    with open(out, "w") as f:
        json.dump(rep, f, indent=2, sort_keys=True)

    common.event(run, "audit", "model audited",
                 unique_params=rep["params_unique"],
                 linear_params=rep["params_transformer_linear"],
                 groups=rep["n_allocation_groups"],
                 linears=rep["n_transformer_linears"])
    print(json.dumps({k: rep[k] for k in (
        "params_unique", "params_transformer_linear", "params_embedding_tied_head",
        "params_other_norms_biases", "n_transformer_linears", "n_allocation_groups",
        "bpp_ladder")}, indent=2))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
