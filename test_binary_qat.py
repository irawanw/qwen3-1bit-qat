"""Smoke gates for binary_qat.py -- run these before any long progressive run.

    python test_binary_qat.py              # unit gates only (CPU, seconds)
    CUDA_VISIBLE_DEVICES=2 python test_binary_qat.py --full   # + whole-model gates

Gates, in the order FINAL-PLAN.md Stage B lists them:
  1. phase 0 reproduces the BF16 model exactly (t=0 makes F the identity)
  2. the hard phase is exactly the Q1_0_g128 deployment quantizer
  3. checkpoint save/load round-trips exactly
  4. weight tying survives conversion, training steps and checkpointing
  5. bpp accounting reports exactly 1.125
plus the algebra the mergeability claim rests on.
"""
import argparse
import math
import os
import sys
import tempfile

import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import binary_qat as bq

FAILED = []


def check(name, ok, detail=""):
    tag = "PASS" if ok else "FAIL"
    print(f"  [{tag}] {name}" + (f"  -- {detail}" if detail else ""), flush=True)
    if not ok:
        FAILED.append(name)


def group(title):
    print(f"\n=== {title} ===", flush=True)


# ---------------------------------------------------------------- 1. the F map
def test_F():
    group("F(x,t) = tanh(t x)/tanh(t)")
    torch.manual_seed(0)
    w = torch.randn(4, 256, dtype=torch.float64)

    y0 = bq._binarize(w, bq.phase_temperature(0), False)
    check("phase 0 temperature is exactly 0", bq.phase_temperature(0) == 0.0,
          f"t(0)={bq.phase_temperature(0)}")
    check("phase 0 is the exact identity", torch.equal(y0, w),
          f"max|dy| = {(y0 - w).abs().max():.3e}")

    hard = bq._binarize(w, 0.0, True)
    wg = w.view(4, 2, 128)
    s = wg.abs().mean(-1, keepdim=True)
    ref = (s * torch.sign(wg)).view_as(w)
    check("hard phase == s_g * sign(w), s_g = absmean(128)", torch.allclose(hard, ref, atol=0, rtol=0),
          f"max|d| = {(hard - ref).abs().max():.3e}")

    # monotone approach to the deployment quantizer across the 20 phases
    d = [float((bq._binarize(w, bq.phase_temperature(c), False) - hard).norm() / hard.norm())
         for c in range(bq.N_PHASES)]
    check("distance to hard quantizer decreases every phase",
          all(d[i] > d[i + 1] for i in range(len(d) - 1)),
          f"phase0 {d[0]:.4f} -> phase{bq.N_PHASES-1} {d[-1]:.4f}")
    check("phase 0 sits at the FP model, not part-way to binary", abs(d[0] - 1.0) < 0.6,
          f"d(0)={d[0]:.4f} (relative Frobenius distance from s*sign)")
    check("last smooth phase is close to but not equal to hard", 0.0 < d[-1] < 0.10,
          f"d({bq.N_PHASES-1})={d[-1]:.4f}, t={bq.phase_temperature(bq.N_PHASES-1):.2f}")

    # t(c) schedule
    ts = [bq.phase_temperature(c) for c in range(bq.N_PHASES)]
    check("t(c) = 1.3 exp(0.22 c) - 1.3, strictly increasing",
          all(ts[i] < ts[i + 1] for i in range(len(ts) - 1)) and abs(ts[-1] - 83.68) < 0.1,
          f"t(19) = {ts[-1]:.3f}")


# ---------------------------------------------------------------- 2. gradients
def test_grad():
    group("backward is the true derivative of the forward map")
    torch.manual_seed(1)
    w = torch.randn(2, 128, dtype=torch.float64, requires_grad=True)

    y = bq._ProgressiveBinarize.apply(w, 0.0, False, 128, bq.EPS)
    g0, = torch.autograd.grad(y.sum(), w)
    check("gradient at phase 0 is exactly 1", torch.equal(g0, torch.ones_like(g0)),
          f"max|g-1| = {(g0 - 1).abs().max():.3e}")

    for c in (5, 12, 19):
        t = bq.phase_temperature(c)
        w2 = w.detach().clone().requires_grad_(True)
        gy = torch.randn(2, 128, dtype=torch.float64)
        y = bq._ProgressiveBinarize.apply(w2, t, False, 128, bq.EPS)
        g, = torch.autograd.grad((y * gy).sum(), w2)
        # numerical reference with the scale held fixed (matches the ds/dw = 0 convention)
        eps = 1e-6
        s = w.detach().view(2, 1, 128).abs().mean(-1, keepdim=True)
        f = lambda x: (s * torch.tanh(t * (x.view(2, 1, 128) / s)) / math.tanh(t)).view(2, 128)
        num = torch.zeros_like(w2)
        idx = [(0, 0), (0, 7), (1, 63), (1, 127)]
        for i, j in idx:
            wp = w.detach().clone(); wp[i, j] += eps
            wm = w.detach().clone(); wm[i, j] -= eps
            num[i, j] = ((f(wp) - f(wm)) * gy).sum() / (2 * eps)
        # scale the tolerance by the largest probed gradient: in the saturated region of
        # tanh the true derivative is ~0, so a per-entry relative error is meaningless there
        ref_mag = max(abs(float(num[i, j])) for i, j in idx)
        err = max(abs(float(g[i, j] - num[i, j])) for i, j in idx) / max(ref_mag, 1e-12)
        check(f"analytic == numerical gradient at phase {c} (t={t:.2f})", err < 1e-6,
              f"max error {err:.2e} of probed max |dy/dw| {ref_mag:.3e}")

    # hard phase: value is the quantizer, gradient is the phase-19 surrogate
    w3 = w.detach().clone().requires_grad_(True)
    yh = bq._ProgressiveBinarize.apply(w3, bq.phase_temperature(bq.N_PHASES), True, 128, bq.EPS)
    gh, = torch.autograd.grad(yh.sum(), w3)
    check("hard phase forward == deployment quantizer",
          torch.equal(yh.detach(), bq._binarize(w.detach(), 0.0, True)))
    check("hard phase gradient is finite and non-zero somewhere",
          bool(torch.isfinite(gh).all()) and float(gh.abs().max()) > 0,
          f"max|g| = {float(gh.abs().max()):.3e}, nonzero frac {float((gh != 0).float().mean()):.4f}")

    # the tape must not retain anything weight-sized (that is the point of the custom Fn)
    big = torch.randn(4096, 4096, requires_grad=True)
    y = bq._ProgressiveBinarize.apply(big, bq.phase_temperature(10), False, 128, bq.EPS)
    saved = getattr(y.grad_fn, "saved_tensors", ())
    check("autograd tape saves only the weight itself",
          len(saved) == 1 and saved[0].data_ptr() == big.data_ptr(),
          f"{len(saved)} saved tensor(s)")


# ---------------------------------------------------------------- 3. modules
def test_modules():
    group("BinaryLinear / BinaryEmbedding")
    torch.manual_seed(2)
    lin = nn.Linear(256, 64, bias=False).to(torch.bfloat16)
    x = torch.randn(3, 7, 256, dtype=torch.bfloat16)
    ref = lin(x)

    bl = bq.BinaryLinear(lin, in_scale=nn.Parameter(torch.ones(256)))
    bl.set_phase(0)
    check("BinaryLinear phase 0 == nn.Linear, bit for bit", torch.equal(bl(x), ref))

    bl.set_phase(bq.N_PHASES)
    wq = bl.effective_weight()
    check("BinaryLinear hard phase == row_scale * s_g * sign(w)",
          torch.equal(wq, bl.row_scale * bq._binarize(bl.weight, 0.0, True, bl.group)))
    vals = (wq / bl.row_scale).view(64, 2, 128)
    uniq = [len(torch.unique(vals[r, g].abs())) for r in range(3) for g in range(2)]
    check("each group of 128 takes exactly one magnitude", all(u == 1 for u in uniq), f"{uniq}")

    emb = nn.Embedding(512, 256).to(torch.bfloat16)
    ids = torch.randint(0, 512, (2, 5))
    be = bq.BinaryEmbedding(emb)
    be.set_phase(0)
    check("BinaryEmbedding phase 0 == nn.Embedding, bit for bit", torch.equal(be(ids), emb(ids)))
    check("BinaryEmbedding preserves output dtype", be(ids).dtype == emb.weight.dtype,
          str(be(ids).dtype))

    # gathering then quantizing == quantizing the full table then gathering.
    # compared in FP32: the module normally rounds its output to the graph dtype (bf16),
    # which would hide a real mismatch behind rounding noise.
    be.set_phase(bq.N_PHASES)
    be.out_dtype = torch.float32
    full = (be.row_scale * bq._binarize(be.weight, 0.0, True, be.group))[ids.reshape(-1)]
    check("row-gathered quantization == full-table quantization",
          torch.equal(be(ids).reshape(-1, 256), full))
    be.out_dtype = emb.weight.dtype

    # payload round-trip
    bl.set_phase(bq.N_PHASES)
    pl = bq.binary_payload(bl)
    deq = bq.dequantize_payload(pl)
    check("payload signs are exactly {-1,+1}",
          set(torch.unique(pl["signs"]).tolist()) <= {-1, 1})
    check("payload round-trips to the effective weight (fp16 scale tolerance)",
          torch.allclose(deq, bl.effective_weight().float(), rtol=1e-3, atol=1e-5),
          f"max|d| = {(deq - bl.effective_weight().float()).abs().max():.3e}")

    # gradient reaches every trainable tensor
    bl.set_phase(8)
    out = bl(x.float())
    out.sum().backward()
    check("grad flows to latent weight", bl.weight.grad is not None and float(bl.weight.grad.abs().sum()) > 0)
    check("grad flows to row_scale", bl.row_scale.grad is not None and float(bl.row_scale.grad.abs().sum()) > 0)
    check("grad flows to in_scale", bl.in_scale.grad is not None and float(bl.in_scale.grad.abs().sum()) > 0)


# ---------------------------------------------------------------- 4. bpp
def test_bpp():
    group("bit accounting")
    check("binary_bpp() == 1.125 exactly", bq.binary_bpp() == 1.125, f"{bq.binary_bpp()}")
    check("1 + 16/128 matches the group formula", bq.binary_bpp(128, 16) == 1 + 16 / 128)
    check("bpp is group-size sensitive (guards a silent g32 regression)",
          bq.binary_bpp(32, 16) == 1.5)


# ---------------------------------------------------------------- 5. mergeability algebra
def test_merge_algebra():
    group("in_scale mergeability (the claim that scales cost 0 bits)")
    torch.manual_seed(3)
    a = torch.randn(64).abs() + 0.1

    # o_proj:  a * (attn @ V)  ==  attn @ (V * a)   -> folds into v_proj rows
    attn = torch.randn(2, 5, 5)
    V = torch.randn(2, 5, 64)
    lhs = a * (attn @ V)
    rhs = attn @ (V * a)
    check("a*(attn@V) == attn@(V*a)  [o_proj -> v_proj rows]",
          torch.allclose(lhs, rhs, atol=1e-5), f"max|d| = {(lhs - rhs).abs().max():.2e}")

    # down_proj:  a * (silu(g) * u)  ==  silu(g) * (a * u)  -> folds into up_proj rows
    g_, u_ = torch.randn(2, 5, 64), torch.randn(2, 5, 64)
    sg = torch.nn.functional.silu(g_)
    check("a*(silu(g)*u) == silu(g)*(a*u)  [down_proj -> up_proj rows]",
          torch.allclose(a * (sg * u_), sg * (a * u_), atol=1e-5))

    # row_scale folds into the FP16 group scales: (r*s)*sign(w) == r*(s*sign(w))
    w = torch.randn(8, 256)
    r = torch.rand(8, 1) + 0.5
    s = w.view(8, 2, 128).abs().mean(-1, keepdim=True)
    sign = torch.sign(w).view(8, 2, 128)
    check("row_scale folds into the group scale", torch.allclose(((r.unsqueeze(-1) * s) * sign),
                                                                 r.unsqueeze(-1) * (s * sign)))


# ---------------------------------------------------------------- 6. sharing vs .to()
def _tiny_model():
    from transformers import AutoModelForCausalLM, Qwen3Config
    cfg = Qwen3Config(hidden_size=128, intermediate_size=256, num_hidden_layers=2,
                      num_attention_heads=4, num_key_value_heads=2, head_dim=32,
                      vocab_size=256, tie_word_embeddings=True, max_position_embeddings=64)
    return AutoModelForCausalLM.from_config(cfg)


def test_schedule():
    group("phase_from_progress ramp")
    hf = 0.15
    pts = [(0.0, 0.0), (0.5, 0.5 / 0.85 * bq.N_PHASES), (1 - hf, bq.N_PHASES), (1.0, bq.N_PHASES)]
    ok = all(abs(bq.phase_from_progress(p, hard_frac=hf) - want) < 1e-9 for p, want in pts)
    check("ramp reaches the hard phase at 1 - hard_frac and stays there", ok,
          " ".join(f"p={p:.2f}->c={bq.phase_from_progress(p, hard_frac=hf):.2f}"
                   for p in (0.0, 0.25, 0.5, 0.85, 1.0)))
    check("progress 0 maps to the exact identity",
          bq.phase_temperature(bq.phase_from_progress(0.0)) == 0.0)
    frac_hard = 1 - (1 - hf)
    check(f"{100*frac_hard:.0f}% of the run trains at the deployment quantizer",
          bq.phase_from_progress(1 - hf + 1e-9, hard_frac=hf) >= bq.N_PHASES)


def test_sharing_survives_dtype_move():
    group("shared Parameters vs nn.Module._apply")
    m = bq.convert_to_progressive_binary(_tiny_model(), verbose=False)
    l0 = m.model.layers[0]
    check("freshly converted model has nothing to repair", bq.retie_shared(m) == 0)

    m = m.to(torch.float64)      # forces _apply to build new Parameter objects
    be, bh = m.get_input_embeddings(), m.get_output_embeddings()
    broke = (be.weight is not bh.weight) or (l0.self_attn.q_proj.in_scale is not
                                             l0.self_attn.k_proj.in_scale)
    fixed = bq.retie_shared(m)
    check(".to(dtype) sharing is either preserved or repaired by retie_shared",
          (be.weight is bh.weight) and (l0.self_attn.q_proj.in_scale is
                                        l0.self_attn.k_proj.in_scale),
          f"_apply broke sharing: {broke}, retie repaired {fixed}")
    check("retie_shared is idempotent", bq.retie_shared(m) == 0)


# ---------------------------------------------------------------- 7. whole model
def test_full_model(model_path, device):
    group(f"whole model ({model_path})")
    from transformers import AutoModelForCausalLM

    model = AutoModelForCausalLM.from_pretrained(model_path, dtype=torch.bfloat16).to(device)
    model.eval()
    model.config.use_cache = False
    torch.manual_seed(4)
    ids = torch.randint(0, 1000, (1, 64), device=device)
    with torch.no_grad():
        ref = model(ids).logits.clone()

    emb_ptr = model.get_input_embeddings().weight.data_ptr()
    head_ptr = model.get_output_embeddings().weight.data_ptr()
    check("source checkpoint is tied", emb_ptr == head_ptr)

    model = bq.convert_to_progressive_binary(model, verbose=True)
    n = bq.set_progressive_phase(model, 0)
    check("every binary module got the phase", n == 28 * 7 + 2, f"{n} modules")

    with torch.no_grad():
        got = model(ids).logits
    check("GATE 1: phase 0 reproduces the BF16 model exactly", torch.equal(got, ref),
          f"max|dlogit| = {(got.float() - ref.float()).abs().max():.3e}")

    # tying
    be = model.get_input_embeddings()
    bh = model.get_output_embeddings()
    check("GATE 4a: tied pair shares the latent weight object", be.weight is bh.weight)
    check("GATE 4b: tied pair shares row_scale", be.row_scale is bh.row_scale)
    check("GATE 4c: tied weight counted once in .parameters()",
          sum(1 for p in model.parameters() if p is be.weight) == 1)

    # in_scale sharing
    l0 = model.model.layers[0]
    check("q/k/v share one in_scale",
          l0.self_attn.q_proj.in_scale is l0.self_attn.k_proj.in_scale is l0.self_attn.v_proj.in_scale)
    check("gate/up share one in_scale", l0.mlp.gate_proj.in_scale is l0.mlp.up_proj.in_scale)
    check("o_proj / down_proj have their own in_scale",
          l0.self_attn.o_proj.in_scale is not l0.self_attn.q_proj.in_scale
          and l0.mlp.down_proj.in_scale is not l0.mlp.gate_proj.in_scale)
    n_shared = sum(1 for p in model.parameters() if p.shape == (2048,) and p.dim() == 1)
    check("shared in_scales are deduped in .parameters()", n_shared <= 28 * 4 + 60,
          f"{n_shared} 1-D 2048 params (28 layers x <=3 unique in_scale + norms)")

    # accounting
    acc = bq.binary_accounting(model)
    print(f"      binarized {acc['binarized_params']:,} | fp16 {acc['fp16_params']:,} "
          f"| total {acc['total_params']:,} | {acc['bytes']/1e6:.1f} MB")
    check("GATE 5a: quantized bpp is exactly 1.125", acc["quantized_bpp"] == 1.125)
    # every binarized weight costs exactly 1 bit + its share of one FP16 group scale
    exact = (acc["binarized_params"] + acc["n_groups"] * 16) / acc["binarized_params"]
    check("GATE 5b: quantized tensors cost exactly 1.125 bpw", exact == 1.125, f"{exact}")
    # the whole-model figure is the 1.125 tensors blended with the FP16 norms, which no
    # 1-bit format quantizes
    fq = acc["binarized_params"] / acc["total_params"]
    expect = 1.125 * fq + 16.0 * (1 - fq)
    check("GATE 5c: whole-model bpp == 1.125 binarized blended with FP16 norms",
          abs(acc["whole_model_bpp"] - expect) < 1e-9 and acc["whole_model_bpp"] < 1.127,
          f"{acc['whole_model_bpp']:.6f} = 1.125*{fq:.6f} + 16*{1-fq:.2e} "
          f"({acc['fp16_params']:,} norm/bias params)")
    check("GATE 5d: serialized size lands near the 248 MB reference",
          235e6 < acc["bytes"] < 260e6, f"{acc['bytes']/1e6:.1f} MB tensor bytes "
          f"(+ GGUF vocab/metadata)")
    check("99.9%+ of parameters are binarized",
          acc["binarized_params"] / acc["total_params"] > 0.999,
          f"{100*acc['binarized_params']/acc['total_params']:.3f}%")

    # phase sweep: distance to the deployment quantizer must fall monotonically
    ds = []
    for c in (0, 5, 10, 15, 19, bq.N_PHASES):
        bq.set_progressive_phase(model, c)
        ds.append((c, bq.binary_stats(model, max_modules=8)["dist_to_hard"]))
    check("dist_to_hard falls monotonically across phases",
          all(ds[i][1] > ds[i + 1][1] for i in range(len(ds) - 1)),
          " ".join(f"c{c}={d:.4f}" for c, d in ds))

    # a real training step at an intermediate phase, then tying must still hold
    bq.set_progressive_phase(model, 6)
    bq.freeze_non_binary(model, train_embeddings=True)
    model.train()
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.SGD(params, lr=1e-4)
    out = model(ids, labels=ids)
    out.loss.backward()
    gnorm = float(torch.nn.utils.clip_grad_norm_(params, 1.0).detach())
    opt.step()
    loss = float(out.loss.detach())
    check("loss is finite and gradients flow", math.isfinite(loss) and gnorm > 0,
          f"loss {loss:.4f}, pre-clip grad norm {gnorm:.3e}")
    check("GATE 4d: tying survives an optimizer step", be.weight is bh.weight
          and torch.equal(be.weight, bh.weight))
    opt.zero_grad(set_to_none=True)
    del opt, out, params
    torch.cuda.empty_cache()

    # scale-init mode
    n_scale = bq.scale_init_mode(model, True)
    check("scale-init leaves only scales trainable",
          all(not p.requires_grad for nm, p in model.named_parameters()
              if not (nm.endswith("row_scale") or nm.endswith("in_scale"))),
          f"{n_scale/1e3:.1f}K trainable")
    bq.scale_init_mode(model, False)

    # checkpoint round-trip, exactly as full_train_progressive.py does it
    with tempfile.TemporaryDirectory() as td:
        path = os.path.join(td, "ck.pt")
        state = {nm: p.detach().cpu().clone() for nm, p in model.named_parameters() if p.requires_grad}
        torch.save({"model": state}, path)
        before = {nm: p.detach().cpu().clone() for nm, p in model.named_parameters()}
        with torch.no_grad():
            for p in model.parameters():
                p.add_(torch.randn_like(p) * 0.01)          # scramble
        ck = torch.load(path, map_location="cpu")
        own = dict(model.named_parameters())
        for k, v in ck["model"].items():
            own[k].data.copy_(v.to(own[k].dtype))
        exact = all(torch.equal(before[nm], p.detach().cpu()) for nm, p in model.named_parameters())
        check("GATE 3: checkpoint save/load round-trips exactly", exact)
        check("GATE 4e: tying survives the round-trip",
              be.weight is bh.weight and torch.equal(be.weight, bh.weight))

    # baked inference model must equal the hard-phase QAT model. Baked IN PLACE: a
    # deepcopy would need a second 6.9 GB of FP32 latents and OOMs a 24 GB card.
    bq.set_progressive_phase(model, bq.N_PHASES)
    model.eval()
    with torch.no_grad():
        qat = model(ids).logits.float().clone()
    torch.cuda.empty_cache()
    baked = bq.bake_for_inference(model, dtype=torch.bfloat16)
    with torch.no_grad():
        bak = baked(ids).logits.float()
    rel = float((qat - bak).abs().max() / qat.abs().max())
    check("GATE 2: baked hard model == hard-phase QAT model", rel < 2e-2,
          f"max relative logit diff {rel:.3e}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--full", action="store_true", help="also run the whole-model gates")
    ap.add_argument("--model", default="/home/green-gpu/bonsai-pilot/models/qwen3-orig")
    ap.add_argument("--dev", default="cuda:0" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    test_F()
    test_grad()
    test_modules()
    test_bpp()
    test_merge_algebra()
    test_sharing_survives_dtype_move()
    test_schedule()
    if args.full:
        test_full_model(args.model, args.dev)

    print()
    if FAILED:
        print(f"{len(FAILED)} GATE(S) FAILED:")
        for f in FAILED:
            print(f"  - {f}")
        sys.exit(1)
    print("all gates pass")


if __name__ == "__main__":
    main()
