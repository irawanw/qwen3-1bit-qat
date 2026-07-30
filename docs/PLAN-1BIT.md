# Plan: reproduce 1-bit Qwen3-1.7B with small loss

Status: active plan. Supersedes any earlier framing that treated a low-bit PTQ model as
the deliverable. **The deliverable is a 1-bit model.** Everything else is instrumentation
or a waypoint.

---

## 1. The target (from the shipped reference, not from assumption)

`prism-ml/Bonsai-1.7B-gguf` — same Qwen3-1.7B base we have.

| property | value |
|---|---|
| format | `Q1_0_g128`: 1 sign bit per weight, one FP16 scale per group of 128, symmetric (no zero point) |
| effective precision | **1.125 bpw** = 1 + 16/128 |
| coverage | **end-to-end**: embeddings, attention projections, MLP projections, **LM head** |
| footprint | **~248 MB** (BF16 original: 3.44 GB) |
| reported GSM8K | **66.3** |
| runtimes | llama.cpp (CUDA/Metal), Apple MLX |

Our BF16 baseline, measured on our own harness (3 seeds, non-thinking sampling):
GSM8K 0.8046, ARC-C 0.7875, HumanEval+ 0.6789, MMLU-Pro 0.3270.

**Success = 1.125 bpw end-to-end, ~250 MB, with task recovery as close to BF16 as we can
drive it.** The reference model's 66.3 GSM8K is the external bar to match or beat.

---

## 2. How FP16 becomes 1-bit without shocking the weights

This is the part that caused confusion. There is **no intermediate stored checkpoint**.
The gradual transition is the temperature schedule itself:

```
F(x, t) = tanh(t*x) / tanh(t)          applied identically in forward AND backward
t(c)    = 1.3 * exp(0.22*c) - 1.3      c = 0 .. 19
```

Measured on `model.layers.14.mlp.down_proj` (relative L2 distance):

| phase | t | vs identity (FP16) | vs sign() (1-bit) |
|---:|---:|---:|---:|
| 0 | 0.00 | **0.0000** | 0.804 |
| 1 | 0.32 | 0.162 | 0.659 |
| 3 | 1.22 | 0.456 | 0.413 |
| 5 | 2.61 | 0.535 | 0.310 |
| 8 | 6.26 | 0.581 | 0.203 |
| 11 | 13.32 | 0.604 | 0.139 |
| 14 | 26.99 | 0.615 | 0.098 |
| 17 | 53.43 | 0.621 | 0.070 |
| 19 | 83.68 | 0.623 | **0.056** |

At `t=0` the function is exactly the identity, so **phase 0 is the unmodified FP16 model**.
As `t` grows it smoothly approaches `sign(x)`. Training runs through every phase, so the
network continuously re-adapts. That ramp — not a 3-bit checkpoint — is the bridge.

What *does* shock the model is abrupt rounding with a detached straight-through estimator
and a global linear alpha. That is exactly the previous `alpha-0.25` run
(GSM8K 19.0%, HumanEval 15.0%). It is a labelled ablation at best; it is not the method.

### What the low-bit PTQ work is actually for

1. **Measurement milestone** — we now know PTQ's ceiling for this checkpoint (below).
2. **Curriculum ordering** — per-group sensitivity says which layer groups to binarize
   later or gate more slowly.
3. **Ablation arm** — a comparison against BinaryLLM-style init. The paper reports
   GPTQ/AWQ preprocessing *hurts* 1-bit recovery, so **latents start from original BF16**,
   not from our W8 candidate.

---

## 3. What is already measured and reusable

Run `artifacts/slq_bridge_20260726_094500`.

PTQ ceiling for this checkpoint (asymmetric GPTQ, g128, 512x2048 calibration):

| transformer bits | whole-model bpp | perplexity cost | gates |
|---|---:|---:|---|
| W8 + act_order | 9.60 | ~0% | DL-pass + TL-pass |
| W7 | 8.78 | +0.2% | near-lossless |
| W6 + act_order | 7.95 | +1.1% | near-lossless |
| W5 | 7.12 | +3.3% | lossy |
| W4 | 6.30 | +11.8% | lossy |

W8 + 8-bit tied head = 8.19 bpp / 1.76 GB, still DL-pass + TL-pass.

**Reading:** post-training rounding alone cannot approach 1.125 bpw. That is a statement
about PTQ, **not** about what training can reach. It is the reason the main line is QAT.

Reusable infrastructure (`slq_bridge/`):

- FP32 distribution metrics: full-vocab EAR, KL, NLL ratio, top-1 agreement, per-domain
  breakdown, bootstrap CIs — the recipe requires these **per phase**, not just loss.
- Frozen, domain-stratified, contamination-checked splits (34,297 docs, 0 benchmark hits,
  guard positive-controlled against GSM8K/HumanEval/HumanEval+/ARC/IFEval/MMLU-Pro).
- Task harness: GSM8K, HumanEval+, ARC-C, MMLU-Pro, 3 seeds, non-thinking sampling.
- Frozen BF16 baseline + formal TL gate with paired per-example bootstrap.
- True bit-packing and honest whole-model bpp accounting (validated to match
  `b + (16+b)/128` to 4 decimals; the Q1_0 symmetric form is `1 + 16/128 = 1.125`).
- Measured throughput: **3,218 tok/s** per RTX 3090 (bs=2, seq 2048, AdamW fused,
  gradient checkpointing, 18.2 GiB peak).

---

## 4. Stages

Each stage has an exit gate. Stop and re-plan if a gate fails.

### S0 — Reference calibration (hours)
Download `prism-ml/Bonsai-1.7B-gguf`, run llama.cpp, evaluate on **our** harness with the
same prompts/seeds/scorer as our BF16 baseline.
**Gate:** we reproduce roughly the reported GSM8K 66.3. Gives an apples-to-apples bar and
validates that the target format behaves as documented.

### S1 — Data (1-2 days, mostly download)
`corpus_v5.jsonl` is only ~66M tokens; a 1B-token run would be 16 epochs over it.
Acquire a broad pretraining corpus (FineWeb-Edu class) plus code and math, tokenized and
packed to 2048. Keep the frozen eval splits untouched and re-run the contamination audit
over any new data.
**Gate:** >= 2B unique tokens packed, contamination audit clean.

### S2 — Binarization trainer (2-3 days)
Implement to the BinaryLLM spec:
- `BinaryLinear` with `F(x,t) = tanh(t*x)/tanh(t)` used **consistently in forward and
  backward** (no detached STE).
- Binary-aware init: per-input-channel scale, learned for ~50 steps with pretrained
  weights frozen.
- Analytical abs-mean scale + additional learnable scale, mergeable at inference.
- 20 phases on `t(c) = 1.3*exp(0.22c) - 1.3`.
- Coverage: attention + MLP + embeddings + LM head (tie preserved).
- DDP across the 3 free GPUs.
- Per-phase logging through the existing distribution-metric harness.

**Smoke gates (before any long run):**
- phase 0 output matches BF16 to metric-floor precision (this is the identity check),
- binarize 2 layers only -> loss recovers within a few hundred steps,
- checkpoint save/load round-trips exactly,
- weight tying survives binarization.

### S3 — Progressive run (2-6 days)
Global batch 128 x 2048 = 262,144 tokens/step. At ~9,700 tok/s on 3 GPUs:

| steps/phase | total steps | tokens | wall time |
|---:|---:|---:|---:|
| 200 | 4,000 | 1.0 B | ~1.3 days |
| 500 | 10,000 | 2.6 B | ~3.1 days |
| 1000 | 20,000 | 5.2 B | ~6.3 days |

AdamW, cosine 1e-4 -> 2e-6, weight decay 0.1. Distillation from the BF16 teacher where it
helps (we already have a teacher-logit caching path).
**Gate:** EAR/KL/NLL logged every phase must degrade smoothly. A cliff between phases means
stop, lower the ramp rate in that region, and resume — do not push through it.

### S4 — Export and verify (1-2 days)
Write `Q1_0_g128` GGUF, load in llama.cpp, confirm ~248 MB and correct generation.
**Gate:** exported model reproduces the in-framework scores.

### S5 — Final evaluation
Full task suite, 3 seeds, against BF16 baseline and against the reference Bonsai model.
Report whole-model bpp, serialized bytes, per-benchmark recovery, and paired bootstrap CIs.

---

## 5. Open blockers

1. **Data volume** — 66M tokens on hand vs >= 2B needed. Requires a download.
2. **Multi-GPU** — all current code is single-GPU; needs DDP. GPUs 0/2/3 free, GPU 1 in use.
3. **GGUF `Q1_0` export** — need a writer plus llama.cpp built locally.
4. **IFEval scorer** — needs `langdetect`, `immutabledict`, `nltk` installed to include
   instruction-following in the suite. Currently reported as an excluded blocker.

---

## 6. Rules carried forward

- Never quote PTQ degradation as evidence about what training can achieve.
- Always report **whole-model** bpp and real serialized bytes, never a quantized-subset
  number. `Q1_0_g128` end-to-end = 1.125 bpw; a 1-bit transformer with a BF16 embedding
  would be 3.82 bpw, which is *worse* than the 3.3 waypoint — the distinction matters.
- Latents start from original BF16. GPTQ-compensated init is an ablation arm only.
- Log distribution metrics every phase, not just loss.
- Append-only artifacts; never overwrite prior evidence.
