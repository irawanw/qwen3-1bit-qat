"""python -m slq_bridge.quantize_embedding --candidate <id> --bits 8

Adds the tied embedding / LM head to an existing transformer-only candidate.

Why this matters: the tied tensor is 311,164,928 parameters -- 18.1% of the model --
and leaving it BF16 puts a floor under whole-model bpp. A W8 transformer with a BF16
head is 9.60 whole-model bpp; quantizing the head to 8 bits takes the same model to
about 8.19. Reporting only the transformer subset would repeat exactly the accounting
error the recipe calls out.

Method: group-wise asymmetric round-to-nearest along the hidden dimension, group 128,
matching the transformer format. RTN rather than GPTQ because this tensor is TIED: as
the LM head it is a linear layer with a well-defined input Hessian, but as the token
embedding it is a lookup table with no matmul at all. GPTQ error compensation would
optimize the logits path while silently distorting the lookup path that feeds every
layer. Weight tying is preserved -- one dequantized tensor serves both uses.

Produces a new candidate `<base>__emb<bits>` that references the base candidate rather
than copying its 1.4 GB of transformer codes.
"""
import argparse
import json
import os
import shutil

import numpy as np
import torch

from . import common
from .gptq import Quantizer, dequantize_from_codes, pack_codes

EMB_TENSOR = "model.embed_tokens"


@torch.no_grad()
def quantize_tensor(W, bits, group_size=128):
    """W: [vocab, hidden] -> codes, scales, zeros (one group per 128 hidden dims)."""
    rows, cols = W.shape
    n_groups = (cols + group_size - 1) // group_size
    codes = torch.zeros(rows, cols, dtype=torch.int32, device=W.device)
    scales = torch.zeros(rows, n_groups, device=W.device)
    zeros = torch.zeros(rows, n_groups, device=W.device)
    for g in range(n_groups):
        lo, hi = g * group_size, min((g + 1) * group_size, cols)
        q = Quantizer(bits).calibrate(W[:, lo:hi])
        codes[:, lo:hi] = q.quantize_codes(W[:, lo:hi]).to(torch.int32)
        scales[:, g] = q.scale
        zeros[:, g] = q.zero
    recon = dequantize_from_codes(codes, scales, zeros, group_size)
    return codes, scales, zeros, float((recon - W).abs().max().item()), recon


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=common.BASE_MODEL)
    ap.add_argument("--run", default=None)
    ap.add_argument("--candidate", required=True, help="transformer-only candidate id")
    ap.add_argument("--bits", type=int, required=True)
    ap.add_argument("--group-size", type=int, default=128)
    a = ap.parse_args()

    run = common.resolve_run(a.run)
    base_dir = os.path.join(run, "models", a.candidate)
    base_meta = json.load(open(os.path.join(base_dir, "meta.json")))
    cid = f"{a.candidate}__emb{a.bits}"
    cand_dir = os.path.join(run, "models", cid)
    if os.path.exists(os.path.join(cand_dir, "meta.json")):
        raise SystemExit(f"{cid} already exists; refusing to overwrite prior evidence")
    os.makedirs(cand_dir, exist_ok=True)

    common.event(run, "quant_emb", "start", candidate=cid, base=a.candidate, bits=a.bits)

    from safetensors import safe_open
    idx = json.load(open(os.path.join(a.model, "model.safetensors.index.json")))
    shard = idx["weight_map"][f"{EMB_TENSOR}.weight"]
    with safe_open(os.path.join(a.model, shard), framework="pt") as f:
        W = f.get_tensor(f"{EMB_TENSOR}.weight").cuda().float()

    codes, scales, zeros, max_abs, recon = quantize_tensor(W, a.bits, a.group_size)
    rel_err = float(((recon - W).norm() / W.norm()).item())

    packed = pack_codes(codes, a.bits)
    sc = scales.half().cpu().numpy()
    zp = pack_codes(zeros.to(torch.int32), a.bits)
    np.save(os.path.join(cand_dir, f"{EMB_TENSOR}.codes.npy"), packed)
    np.save(os.path.join(cand_dir, f"{EMB_TENSOR}.scales.npy"), sc)
    np.save(os.path.join(cand_dir, f"{EMB_TENSOR}.zeros.npy"), zp)

    audit = json.load(open(os.path.join(run, "reports", "model_audit.json")))
    tb = base_meta["bpp"]
    emb_bytes = int(packed.nbytes + sc.nbytes + zp.nbytes)
    quant_bytes = tb["code_bytes"] + tb["scale_bytes"] + tb["zero_bytes"]
    whole_bytes = quant_bytes + emb_bytes + audit["params_other_norms_biases"] * 2
    q_params = tb["quantized_params"] + audit["params_embedding_tied_head"]

    meta = {
        "candidate_id": cid,
        "base_candidate": a.candidate,
        "base_model": a.model,
        "bits": base_meta["bits"],
        "group_size": a.group_size,
        "act_order": base_meta.get("act_order"),
        "damp_percent": base_meta.get("damp_percent"),
        "calib_split": base_meta.get("calib_split"),
        "n_calib_sequences": base_meta.get("n_calib_sequences"),
        "embedding": {
            "tensor": EMB_TENSOR, "bits": a.bits, "group_size": a.group_size,
            "method": "group-wise asymmetric RTN (tied tensor: no Hessian for the "
                      "lookup path, so GPTQ compensation is not applied)",
            "shape": list(codes.shape), "n_groups": int(scales.shape[1]),
            "code_bytes": int(packed.nbytes), "scale_bytes": int(sc.nbytes),
            "zero_bytes": int(zp.nbytes),
            "roundtrip_max_abs": max_abs,
            "relative_weight_error": rel_err,
            "tie_preserved": True,
        },
        "bpp": {
            "quantized_params": q_params,
            "nominal_quantized_bpp": float(base_meta["bits"]),
            "embedding_bits": float(a.bits),
            "effective_quantized_bpp": 8.0 * (quant_bytes + emb_bytes) / q_params,
            "effective_transformer_bpp": tb["effective_quantized_bpp"],
            "effective_embedding_bpp": 8.0 * emb_bytes / audit["params_embedding_tied_head"],
            "effective_whole_model_bpp": 8.0 * whole_bytes / audit["params_unique"],
            "serialized_bytes": int(whole_bytes),
            "code_bytes": tb["code_bytes"], "scale_bytes": tb["scale_bytes"],
            "zero_bytes": tb["zero_bytes"], "embedding_bytes": emb_bytes,
            "embedding_policy": f"tied embedding/LM head quantized to {a.bits} bits "
                                f"(group {a.group_size}, asymmetric RTN), tie preserved",
            "coverage_note": f"{q_params:,} of {audit['params_unique']:,} unique params "
                             f"quantized ({100.0 * q_params / audit['params_unique']:.2f}%)",
        },
        "tensors": base_meta["tensors"],
        "env": common.env_info(),
    }
    with open(os.path.join(cand_dir, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2, sort_keys=True)

    common.append_jsonl(os.path.join(run, "quantization.jsonl"), {
        "candidate_id": cid, "base_candidate": a.candidate,
        "embedding_bits": a.bits, "embedding_rel_err": rel_err,
        **meta["bpp"]})
    common.event(run, "quant_emb", "done", candidate=cid,
                 embedding_rel_err=round(rel_err, 6),
                 effective_whole_model_bpp=round(meta["bpp"]["effective_whole_model_bpp"], 4),
                 was=round(tb["effective_whole_model_bpp"], 4),
                 serialized_mb=round(whole_bytes / 1e6, 1))
    print(json.dumps(meta["bpp"], indent=2))


if __name__ == "__main__":
    main()
