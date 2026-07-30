"""python -m slq_bridge.export_binary_hf --ckpt <qat.ckpt> --phase 20 --out <dir>

Materialise a progressive-binarization QAT checkpoint as a plain BF16 Qwen3 directory so
the existing task harness (`eval_tasks.py --model <dir>`) can score it. The weights are
the real Q1_0_g128 values -- only their STORAGE is BF16 here, so accuracy is exactly the
deployed model's.

`in_scale` is folded into the weight COLUMNS: y = W(a*x) = (W diag(a)) x, numerically
identical. Note this is deliberately NOT how the GGUF exporter must do it -- folding into
columns breaks the 1-bit block structure (weights inside one group of 128 would need
different scales). For the GGUF path `in_scale` folds into the PRODUCING tensor instead,
per the table in reports/stage_b_binary_qat.md. Here we only need numerical equivalence.

`row_scale` folds into the group scale, which is exact and is what the real exporter does.
"""
import argparse
import json
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import binary_qat as bq

from . import common


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=common.BASE_MODEL)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--phase", type=float, default=float(bq.N_PHASES))
    ap.add_argument("--phases", type=int, default=bq.N_PHASES)
    ap.add_argument("--out", required=True)
    ap.add_argument("--dev", default="cuda:0")
    a = ap.parse_args()

    from transformers import AutoTokenizer

    model = common.load_model(a.base, seed=20260726).to(a.dev)
    model = bq.convert_to_progressive_binary(model, latent_dtype=torch.float32,
                                             n_phases=a.phases, verbose=False)
    bq.retie_shared(model)

    ck = torch.load(a.ckpt, map_location="cpu")
    own = dict(model.named_parameters())
    missing = [k for k in ck["model"] if k not in own]
    if missing:
        raise SystemExit(f"{len(missing)} checkpoint params absent from this model "
                         f"(e.g. {missing[:3]}) -- conversion options do not match")
    for k, v in ck["model"].items():
        own[k].data.copy_(v.to(own[k].dtype))
    bq.set_progressive_phase(model, a.phase)

    acc = bq.binary_accounting(model)
    stats = bq.binary_stats(model, max_modules=8)
    print(f"[export] step {ck.get('step')} phase {a.phase} | {acc['quantized_bpp']:.3f} bpw "
          f"quantized / {acc['whole_model_bpp']:.4f} whole | dist_to_hard "
          f"{stats['dist_to_hard']:.4f}", flush=True)

    # collect effective weights BEFORE mutating the module tree
    eff, emb_w = {}, None
    for name, m in model.named_modules():
        if isinstance(m, bq.BinaryLinear):
            w = m.effective_weight().detach()
            if m.in_scale is not None:
                w = w * m.in_scale.detach().to(w.dtype).unsqueeze(0)   # fold into columns
            eff[name] = w.to(torch.bfloat16)
        elif isinstance(m, bq.BinaryEmbedding):
            wq = bq._binarize(m.weight, 0.0 if m.is_hard else m.temperature,
                              m.is_hard, m.group)
            emb_w = (m.row_scale * wq).detach().to(torch.bfloat16)
            eff[name] = emb_w

    # rebuild a stock model and write the values in
    out = common.load_model(a.base, seed=20260726)
    sd = out.state_dict()
    n = 0
    for name, w in eff.items():
        key = f"{name}.weight"
        if key not in sd:
            raise SystemExit(f"no slot for {key} in the stock state dict")
        if tuple(sd[key].shape) != tuple(w.shape):
            raise SystemExit(f"shape mismatch {key}: {tuple(sd[key].shape)} vs {tuple(w.shape)}")
        sd[key].copy_(w.to(sd[key].dtype).cpu())
        n += 1
    out.load_state_dict(sd)
    # the tied pair shares one latent and one row_scale, so both sides already match;
    # assert it rather than trusting it
    if out.config.tie_word_embeddings:
        e = out.get_input_embeddings().weight
        h = out.get_output_embeddings().weight
        assert torch.equal(e, h), "tie broken during export"

    os.makedirs(a.out, exist_ok=True)
    # write safetensors directly: save_pretrained routes through accelerate -> deepspeed,
    # which probes for nvcc and dies in this environment. Tied tensors are cloned because
    # safetensors refuses shared storage.
    import shutil

    from safetensors.torch import save_file
    tensors = {k: v.detach().cpu().contiguous().clone() for k, v in out.state_dict().items()}
    save_file(tensors, os.path.join(a.out, "model.safetensors"), metadata={"format": "pt"})
    for fn in os.listdir(a.base):
        if fn.endswith((".json", ".txt", ".model")) and fn != "model.safetensors.index.json":
            shutil.copy2(os.path.join(a.base, fn), os.path.join(a.out, fn))
    with open(os.path.join(a.out, "binary_export.json"), "w") as f:
        json.dump({"ckpt": a.ckpt, "step": ck.get("step"), "phase": a.phase,
                   "tensors_written": n, "accounting": acc,
                   "note": "BF16 storage of Q1_0_g128 values; in_scale folded into "
                           "weight columns (equivalent, not the GGUF layout)"}, f, indent=2)
    print(f"[export] wrote {n} tensors -> {a.out}", flush=True)


if __name__ == "__main__":
    main()
