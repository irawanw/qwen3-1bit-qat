"""python -m slq_bridge.quantize_gptq --bits 8 -- uniform asymmetric GPTQ ladder.

Walks the decoder blocks in order. For each block it accumulates the input Hessian
of each linear from the calibration split, quantizes in true-sequential group order
(qkv -> o -> gate/up -> down, the same grouping the allocator will later use), then
re-runs the block with the quantized weights so the next block calibrates on the
error it will actually receive.

Artifacts per candidate, under models/<candidate_id>/:
  <tensor>.codes.npy   true b-bit packed integer codes
  <tensor>.scales.npy  FP16 per-group scales
  <tensor>.zeros.npy   b-bit packed per-group zero points
  meta.json            shapes, bits, group size, byte counts, per-tensor proxy loss

Only the quantized representation is stored; a candidate is rehydrated into a BF16
model by load_candidate(), so disk cost stays near the real compressed size.
"""
import argparse
import json
import os
import time

import numpy as np
import torch

from . import common, runner
from .gptq import GPTQ, dequantize_from_codes, pack_codes, unpack_codes

SEQUENTIAL_GROUPS = (
    ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"),
    ("self_attn.o_proj",),
    ("mlp.gate_proj", "mlp.up_proj"),
    ("mlp.down_proj",),
)


def candidate_id(bits, group_size, act_order, damp, tag=""):
    return (f"w{bits}_g{group_size}_asym"
            + ("_actorder" if act_order else "")
            + (f"_damp{damp:g}" if damp != 0.01 else "")
            + (f"_{tag}" if tag else ""))


@torch.no_grad()
def capture_block_inputs(model, tokens, device, batch=1):
    """Run the embedding stack once and catch what block 0 receives."""
    layers = model.model.layers
    cache = {"kwargs": None}
    inps = []

    class Catcher(torch.nn.Module):
        def __init__(self, mod):
            super().__init__()
            self.mod = mod

        def forward(self, hidden_states, **kwargs):
            inps.append(hidden_states.detach().to("cpu"))
            cache["kwargs"] = kwargs
            raise RuntimeError("_caught")

    layers[0] = Catcher(layers[0])
    for i in range(0, tokens.shape[0], batch):
        try:
            model(input_ids=tokens[i:i + batch].to(device))
        except RuntimeError as e:
            if "_caught" not in str(e):
                raise
    layers[0] = layers[0].mod
    return inps, cache["kwargs"]


def bits_resolver(bits, allocation=None):
    """Returns fn(tensor_name) -> bitwidth.

    With an allocation, each tensor is quantized at its own assigned width inside a
    single sequential pass. This matters: GPTQ pushes each layer's rounding error into
    the columns it has not quantized yet, so a mixed model assembled from separate
    uniform runs carries compensation computed for the wrong neighbours.
    """
    if not allocation:
        return lambda tname: bits
    def resolve(tname):
        layer, gname = common.group_of(tname)
        return int(allocation[f"L{layer:02d}.{gname}"])
    return resolve


@torch.no_grad()
def quantize_model(model, tokens, bits, group_size, damp_percent, act_order,
                   run, cand_dir, device="cuda", allocation=None):
    bits_for = bits_resolver(bits, allocation)
    layers = model.model.layers
    inps, kwargs = capture_block_inputs(model, tokens, device)
    common.event(run, "gptq", "captured block-0 inputs", n=len(inps),
                 shape=list(inps[0].shape), kwargs=sorted(kwargs.keys()))

    meta = {"tensors": {}, "bits": bits, "group_size": group_size,
            "mixed_precision": bool(allocation), "allocation": allocation,
            "damp_percent": damp_percent, "act_order": act_order,
            "n_calib_sequences": len(inps), "seq_len": int(tokens.shape[1])}
    t0 = time.time()

    for li in range(len(layers)):
        block = layers[li].to(device)
        linears = {n: m for n, m in block.named_modules()
                   if isinstance(m, torch.nn.Linear)}

        for group in SEQUENTIAL_GROUPS:
            present = [n for n in group if n in linears]
            if not present:
                continue
            gptq = {n: GPTQ(linears[n], bits_for(f"model.layers.{li}.{n}"), group_size)
                    for n in present}
            handles = []
            for n in present:
                def hook(mod, inp, out, n=n):
                    gptq[n].add_batch(inp[0].data)
                handles.append(linears[n].register_forward_hook(hook))
            for x in inps:
                block(x.to(device), **kwargs)
            for h in handles:
                h.remove()

            for n in present:
                res = gptq[n].quantize(damp_percent=damp_percent, act_order=act_order)
                gptq[n].free()
                tname = f"model.layers.{li}.{n}"
                save_tensor(cand_dir, tname, res, bits_for(tname), meta)
                common.event(run, "gptq", "quantized", tensor=tname,
                             bits=bits_for(tname),
                             proxy_loss=round(res["proxy_loss"], 3),
                             roundtrip_max_abs=res["roundtrip_max_abs"],
                             elapsed_min=round((time.time() - t0) / 60, 1),
                             vram_mb=common.peak_vram_mb())
            del gptq

        # Re-run the block with quantized weights: the next block must calibrate
        # on the activations it will really see.
        outs = []
        for x in inps:
            y = block(x.to(device), **kwargs)
            if isinstance(y, tuple):
                y = y[0]
            outs.append(y.detach().to("cpu"))
        inps = outs
        layers[li] = block
        torch.cuda.empty_cache()

    meta["runtime_seconds"] = round(time.time() - t0, 1)
    meta["peak_vram_mb"] = common.peak_vram_mb()
    return meta


def save_tensor(cand_dir, tname, res, bits, meta):
    codes = res["codes"]
    packed = pack_codes(codes, bits)
    scales = res["scales"].half().cpu().numpy()
    zeros_packed = pack_codes(res["zeros"].to(torch.int32), bits)
    np.save(os.path.join(cand_dir, f"{tname}.codes.npy"), packed)
    np.save(os.path.join(cand_dir, f"{tname}.scales.npy"), scales)
    np.save(os.path.join(cand_dir, f"{tname}.zeros.npy"), zeros_packed)
    meta["tensors"][tname] = {
        "shape": list(codes.shape), "bits": bits,
        "n_groups": res["n_groups"],
        "code_bytes": int(packed.nbytes),
        "scale_bytes": int(scales.nbytes),
        "zero_bytes": int(zeros_packed.nbytes),
        "params": int(codes.numel()),
        "proxy_loss": res["proxy_loss"],
        "roundtrip_max_abs": res["roundtrip_max_abs"],
    }


def _load_packed(cand_dir, tname, bits, rows, cols, n_groups, device):
    codes = torch.from_numpy(
        unpack_codes(np.load(os.path.join(cand_dir, f"{tname}.codes.npy")),
                     bits, rows * cols).reshape(rows, cols).astype(np.int16)
    ).to(device).float()
    scales = torch.from_numpy(
        np.load(os.path.join(cand_dir, f"{tname}.scales.npy"))).to(device).float()
    zeros = torch.from_numpy(
        unpack_codes(np.load(os.path.join(cand_dir, f"{tname}.zeros.npy")),
                     bits, rows * n_groups).reshape(rows, n_groups).astype(np.int16)
    ).to(device).float()
    return codes, scales, zeros


def load_candidate(model, cand_dir, device="cuda"):
    """Rehydrate a quantized candidate into a live BF16 model, in place.

    A candidate carrying `base_candidate` is an embedding overlay: the transformer
    tensors come from the base candidate directory, then the tied embedding/LM head
    is replaced from this one.
    """
    meta = json.load(open(os.path.join(cand_dir, "meta.json")))
    bits = meta["bits"]
    gs = meta["group_size"]
    params = dict(model.named_parameters())

    tensor_dir = cand_dir
    if meta.get("base_candidate"):
        tensor_dir = os.path.join(os.path.dirname(cand_dir), meta["base_candidate"])

    for tname, t in meta["tensors"].items():
        out, cols = t["shape"]
        # mixed-precision candidates carry a per-tensor bitwidth; uniform ones do not
        tbits = t.get("bits", bits)
        codes, scales, zeros = _load_packed(tensor_dir, tname, tbits, out, cols,
                                            t["n_groups"], device)
        W = dequantize_from_codes(codes, scales, zeros, gs)
        params[f"{tname}.weight"].data.copy_(W.to(params[f"{tname}.weight"].dtype))

    emb = meta.get("embedding")
    if emb:
        rows, cols = emb["shape"]
        codes, scales, zeros = _load_packed(cand_dir, emb["tensor"], emb["bits"],
                                            rows, cols, emb["n_groups"], device)
        W = dequantize_from_codes(codes, scales, zeros, emb["group_size"])
        p = params[f"{emb['tensor']}.weight"]
        p.data.copy_(W.to(p.dtype))
        # Weight tying must survive: the lookup and the output projection have to
        # read the same dequantized tensor, or the candidate is not the model we
        # measured the bpp of.
        head = model.get_output_embeddings()
        if head is not None and head.weight.data_ptr() != p.data_ptr():
            head.weight.data.copy_(W.to(head.weight.dtype))
    return meta


def bpp_accounting(meta, audit):
    """Real byte counts -> the three required precision numbers."""
    code_b = sum(t["code_bytes"] for t in meta["tensors"].values())
    scale_b = sum(t["scale_bytes"] for t in meta["tensors"].values())
    zero_b = sum(t["zero_bytes"] for t in meta["tensors"].values())
    q_params = sum(t["params"] for t in meta["tensors"].values())
    emb = audit["params_embedding_tied_head"]
    other = audit["params_other_norms_biases"]
    unique = audit["params_unique"]
    quant_bytes = code_b + scale_b + zero_b
    whole_bytes = quant_bytes + (emb + other) * 2
    return {
        "quantized_params": q_params,
        "nominal_quantized_bpp": float(meta["bits"]),
        "effective_quantized_bpp": 8.0 * quant_bytes / q_params,
        "effective_whole_model_bpp": 8.0 * whole_bytes / unique,
        "serialized_bytes": int(whole_bytes),
        "code_bytes": code_b, "scale_bytes": scale_b, "zero_bytes": zero_b,
        "embedding_policy": "tied embedding/LM head kept BF16 (not quantized)",
        "coverage_note": f"{q_params:,} of {unique:,} unique params quantized "
                         f"({100.0 * q_params / unique:.2f}%)",
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=common.BASE_MODEL)
    ap.add_argument("--run", default=None)
    ap.add_argument("--bits", type=int, default=8,
                    help="uniform bitwidth; ignored when --allocation is given")
    ap.add_argument("--allocation", default=None,
                    help="allocation json -> single-pass sequential mixed GPTQ")
    ap.add_argument("--group-size", type=int, default=128)
    ap.add_argument("--damp-percent", type=float, default=0.01)
    ap.add_argument("--act-order", action="store_true")
    ap.add_argument("--calib-split", default="gptq_calib")
    ap.add_argument("--n-calib", type=int, default=512)
    ap.add_argument("--tag", default="", help="suffix for the candidate id (smoke runs)")
    a = ap.parse_args()

    run = common.resolve_run(a.run)
    allocation = None
    if a.allocation:
        apath = a.allocation if os.path.isabs(a.allocation) else os.path.join(run, a.allocation)
        spec = json.load(open(apath))
        allocation = spec["allocation"]
        cid = a.tag or f"seqmixed_b{spec['budget_requested']:g}_{spec['allocation_hash']}"
    else:
        cid = candidate_id(a.bits, a.group_size, a.act_order, a.damp_percent, a.tag)
    cand_dir = os.path.join(run, "models", cid)
    if os.path.exists(os.path.join(cand_dir, "meta.json")):
        raise SystemExit(f"{cid} already exists; refusing to overwrite prior evidence")
    os.makedirs(cand_dir, exist_ok=True)

    common.event(run, "gptq", "start", candidate=cid, bits=a.bits,
                 group_size=a.group_size, damp=a.damp_percent, act_order=a.act_order,
                 calib_split=a.calib_split, n_calib=a.n_calib)

    tokens, _ = runner.load_split(run, a.calib_split, limit=a.n_calib)
    model = common.load_model(a.model, seed=20260726)
    meta = quantize_model(model, tokens, a.bits, a.group_size, a.damp_percent,
                          a.act_order, run, cand_dir, allocation=allocation)
    meta["candidate_id"] = cid
    meta["calib_split"] = a.calib_split
    meta["base_model"] = a.model
    meta["env"] = common.env_info()

    audit = json.load(open(os.path.join(run, "reports", "model_audit.json")))
    meta["bpp"] = bpp_accounting(meta, audit)
    with open(os.path.join(cand_dir, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2, sort_keys=True)

    common.append_jsonl(os.path.join(run, "quantization.jsonl"), {
        "candidate_id": cid, "bits": a.bits, "group_size": a.group_size,
        "act_order": a.act_order, "damp_percent": a.damp_percent,
        "calib_split": a.calib_split, "n_calib": len(tokens),
        "runtime_seconds": meta["runtime_seconds"], "peak_vram_mb": meta["peak_vram_mb"],
        "worst_roundtrip_max_abs": max(t["roundtrip_max_abs"]
                                       for t in meta["tensors"].values()),
        **meta["bpp"],
    })
    common.event(run, "gptq", "done", candidate=cid,
                 effective_quantized_bpp=round(meta["bpp"]["effective_quantized_bpp"], 4),
                 effective_whole_model_bpp=round(meta["bpp"]["effective_whole_model_bpp"], 4),
                 serialized_mb=round(meta["bpp"]["serialized_bytes"] / 1e6, 1),
                 runtime_min=round(meta["runtime_seconds"] / 60, 1))
    print(json.dumps(meta["bpp"], indent=2))


if __name__ == "__main__":
    main()
