# Stage B — progressive binarization module (`binary_qat.py`)

Closes Stage B of `FINAL-PLAN.md` Part 3. Written 2026-07-29. GPUs 2 and 3.

Deliverables: `binary_qat.py` (module), `test_binary_qat.py` (gates),
`full_train_progressive.py --quant binary` (wiring).

## What was built

The deployment target is `Q1_0_g128`: per group of 128 weights along the input dim,
one sign bit each plus one FP16 group scale, symmetric with no zero point —
**1 + 16/128 = 1.125 bits per weight**.

Training reaches it by annealing the sign function rather than snapping onto it
(BinaryLLM, arXiv:2508.06974):

    F(x, t) = tanh(t·x) / tanh(t),   x = w / s_g,   s_g = mean(|w|) over the group
    t(c)    = 1.3·exp(0.22·c) − 1.3,  c = 0 … 19,  then one HARD phase

`t(0) = 0` makes `F` the identity, so **phase 0 is the original model bit for bit** —
verified, not asserted (max |Δlogit| = 0.000e+00 over the full 1.7B model). `t(19) =
83.68` is close to but not equal to `sign`, so phase 20 is the true quantizer with the
phase-19 surrogate kept as the backward.

The surrogate is used **consistently in forward and backward** below phase 20 — no
detached box STE. `_ProgressiveBinarize` recomputes `tanh` inside its backward instead
of saving it, so the autograd tape holds only the weight itself (verified: exactly one
saved tensor, aliasing the parameter). That matters at this scale — the tied embedding
alone is 311M weights, and a saved intermediate per binarized tensor would add ~6.9 GB.

The group scale is held constant w.r.t. `w` (`ds/dw = 0`). At `t = 0` the `s` dependence
cancels algebraically, so identity holds in the gradient too (measured: `dy/dw` is
exactly 1.0). At `t > 0` the analytic backward matches a central-difference reference to
1.3e-9 relative at every phase probed.

### Coverage is end-to-end

The 1.125 bpw target is a whole-model number, so the tied embedding / LM head is
binarized too, sharing one latent weight *and* one row scale so the pair dequantizes to
literally the same matrix. 99.993% of parameters are binarized; only 123,904 norm and
bias parameters stay FP16.

### Learnable scales cost zero stored bits

Two learnable scales per matrix, both mergeable at inference:

| scale | shape | merges into |
|---|---|---|
| `row_scale` | [out, 1] | that row's FP16 group scales (`s_g *= row_scale`) |
| `in_scale` (q/k/v, shared) | [in] | `input_layernorm.weight` |
| `in_scale` (gate/up, shared) | [in] | `post_attention_layernorm.weight` |
| `in_scale` (o_proj) | [in] | `v_proj` rows, via `a·(attn@V) = attn@(V·a)` |
| `in_scale` (down_proj) | [in] | `up_proj` rows, via `a·(silu(g)·u) = silu(g)·(a·u)` |

Consumers of the same activation **share one `in_scale` object** — three separate
scales on q/k/v could not all fold into one norm weight, and the mergeability claim
would be false. The tests check both the sharing and the algebra.

### Binary-aware init is already satisfied in closed form

The paper's binary-aware init exists because a badly scaled binarization is a bad
starting point. For this quantizer that part is closed-form: minimising
`Σ(wᵢ − s·sign(wᵢ))²` over `s` gives `s = mean(|w|)` — absmean **is** the least-squares
optimal binary scale, applied per group of 128. So `row_scale = 1` starts at its
optimum by construction, and the identity property survives.

What that argument does *not* cover is activation-aware scaling, which is what
`in_scale` would capture. `scale_init_mode()` is provided to train scales alone with
the latents frozen, but it is **off by default** and left as a Stage C ablation — turning
it on before the ramp would give phase 0 non-unit scales and forfeit exact identity, so
it has to earn its place with a measurement.

## Gates

All gates in `test_binary_qat.py`. Unit gates: `python3 test_binary_qat.py`.
Whole-model gates: `CUDA_VISIBLE_DEVICES=2,3 python3 test_binary_qat.py --full`.

| # | gate | result |
|---|---|---|
| 1 | phase 0 reproduces the BF16 model | **max \|Δlogit\| = 0.000e+00** |
| 2 | baked hard model == hard-phase QAT model | max relative Δ = 0.000e+00 |
| 3 | checkpoint save/load round-trips exactly | exact |
| 4 | weight tying survives conversion, an optimizer step and a checkpoint | shared object, equal values |
| 5 | bpp accounting | 1.125 quantized / 1.126071 whole model / 242.2 MB |
| — | loss recovers after binarization | see below |

`1.126071 = 1.125 × 0.999928 + 16 × 7.20e-05` — the excess over 1.125 is the 123,904
FP16 norm/bias parameters, which no 1-bit format quantizes. 242.2 MB of tensor bytes
plus GGUF vocab and metadata is consistent with the reference model's ~248 MB.

Also checked: the analytic-vs-numerical gradient at phases 5/12/19; `sign` values are
exactly {−1,+1}; each group of 128 dequantizes to exactly one magnitude; the payload
round-trips; `dist_to_hard` falls monotonically across all 20 phases (0.752 → 0.054 →
0.000); gradients reach latents, `row_scale` and `in_scale`; shared parameters survive
`nn.Module._apply` (they do in torch 2.x, and `retie_shared()` repairs them if a future
version stops).

### Recovery gate

Layers 13 and 14 binarized (mid layers — the most sensitive band measured in Phase 3),
pinned at the **hard** quantizer, only those 82M parameters trainable, blended KL+CE on
the cached teacher, lr 2e-4, bs 1 × 256 tokens.

| step | KL | LM CE |
|---:|---:|---:|
| 0 (just binarized) | 1.596 | 2.691 |
| 25 | 0.509 | 1.346 |
| 50 | 0.303 | 1.021 |
| 100 | 0.273 | 0.971 |
| 375 | 0.255 | 0.851 |

FP reference on the same batch stream is KL 0.269 / CE 1.458. **Two 1-bit mid layers
recover fully within ~50–100 steps (~20k tokens).** CE ends *below* the FP reference
because the student is now fitting the training stream rather than reproducing an
untouched teacher; KL is the comparable number.

These are running means over the training stream, not the frozen evaluation splits —
a smoke signal, not a bridge measurement. The real numbers come from
`slq_bridge/eval_distribution.py` on `distribution_valid`.

## Trainer wiring

`full_train_progressive.py` keeps its resumability, atomic checkpoints, signal
handling, RNG state and blended KL+CE loss. Added:

- `--quant {ternary,binary}` — the ternary arm is untouched and still runnable.
- `--phases`, `--hard-frac` — the ramp finishes at `1 − hard_frac` of the token budget
  so the final 15% trains **at** the deployment quantizer. Not optional: phase 19 is
  still 5.4% (relative Frobenius) away from hard.
- `--split-layer N --dev2` — two-GPU pipeline split via a layer-granular `device_map`.
- `--binary-layers`, `--hold-phase`, `--no-binary-embeddings` — diagnostic knobs
  (the recovery gate above uses all three).

### Memory: a single 24 GB card is not enough

Binary QAT trains all 1.72B parameters and needs FP32 latents. BF16 latents were
rejected on arithmetic, not preference: with weights ~1e-2 and lr 2e-4, per-step
updates are ~1e-4 relative, while BF16's epsilon is 3.9e-3 relative — every update
would round away.

    FP32 latents 6.88 GB + FP32 grads 6.88 GB + AdamW8bit state 3.44 GB = 17.2 GB

plus activations and the transient quantized copy of the 311M-parameter head. Measured
peak on one card was 22.3 GB allocated, OOM-ing on a 1.16 GB gradient allocation, and
`expandable_segments` did not close the gap. Split at layer 16 across GPUs 2 and 3 it
runs at **11.2 GB peak on GPU 2**, leaving room for the real batch size and sequence
length. The logits stay on dev2 with the loss, so the `[B, L, 151936]` tensor never
crosses the bus.

## Carried into Stage C

- The early phases are more violent than the phase index suggests. `dist_to_hard`
  is already 0.30 at phase 5 and 0.15 at phase 10 — the schedule spends over half its
  weight-space distortion in the first quarter of the ramp. Token budget per phase must
  be front-loaded accordingly, and each phase's loss spike needs room to recover.
- Pre-clip gradient norms reach ~2.2e3 at mid phases. The existing global clip at 1.0
  handles it, but the late phases have the opposite problem: `t/tanh(t) = 83.7`
  multiplied by a `sech²` that is ~0 almost everywhere, so gradients concentrate on the
  few weights near a sign flip.
- **Do not initialise from the GPTQ W8 model.** The paper reports AWQ/GPTQ
  preprocessing is worse than binary-aware init at 1 bit; latents start from BF16, and
  the W8 model stays a labelled ablation arm.
