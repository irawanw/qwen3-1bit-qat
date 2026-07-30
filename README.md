# Reproducing a 1-bit Qwen3-1.7B

Training **Qwen3-1.7B** down to **`Q1_0_g128` — 1.125 bits per weight, end to end, ~242 MB**,
and measuring honestly what that costs.

The target is PrismML's shipped **1-bit Bonsai 1.7B** (`Q1_0_g128`, 0.24 GB). Read from
[its whitepaper](artifacts/slq_bridge_20260726_094500/reports/reference_model_facts.md)
rather than assumed:

| | size | avg score (6 benchmarks) |
|---|---:|---:|
| Qwen3 1.7B (FP16) | 3.44 GB | **66.57** |
| 1-bit Bonsai 1.7B | **0.24 GB** | **49.60** |

**The bar is ~74.5% retention, not near-lossless.** A working 1-bit model of this size gives
up a quarter of its average benchmark capability for 14x compression; the reference's own
selling point is intelligence *per gigabyte*, not parity. Its GSM8K of 66.3 is its strongest
single result (MATH-500 34.4, IFBench 13.8), so quoting GSM8K alone overstates it.

**The method is not disclosed** — the whitepaper credits *"proprietary Caltech intellectual
property"* and gives no recipe, budget or data description. What follows is therefore an
independent reconstruction from public research, not a reproduction of theirs.

Status: **the quantization method works and is verified; the trained model is not there yet.**
A 20M-token pilot produced a real 1-bit model that is 107x better than cold conversion and
still non-functional on tasks. Details below, including the parts that failed.

---

## The format

Per group of 128 weights along the input dim: **one sign bit each, plus one shared FP16 scale.**
Symmetric, no zero point.

```
w_q = s_g * sign(w),    s_g = mean(|w|) over the group
bits/weight = 1 + 16/128 = 1.125
```

Everything is binarized including the tied embedding / LM head — 99.993% of parameters.
Only 123,904 norm and bias parameters stay FP16, which is why the whole-model figure is
1.126071 rather than 1.125 exactly.

| | |
|---|---:|
| unique parameters | 1,720,574,976 |
| binarized | 1,720,451,072 (99.993%) |
| FP16 (norms, biases) | 123,904 |
| tensor bytes | **242.2 MB** |

---

## Part 1 — Post-training quantization: the boundary is ~8 bits

Before training anything, we measured how far plain rounding gets. Asymmetric GPTQ,
group size 128, act_order, 512x2048 calibration, scored on frozen contamination-checked
splits with an FP32 output head.

| candidate | bpw (whole model) | EAR | KL | NLL ratio | verdict |
|---|---:|---:|---:|---:|---|
| **W8 + act_order + 8-bit tied head** | **8.19** | 0.99158 | 0.00129 | 0.9991 | **bridge-pass, 1.76 GB** |
| W8 + act_order | 9.60 | 0.99194 | 0.00123 | 0.9996 | bridge-pass |
| W7 + act_order | 8.78 | 0.98813 | 0.00254 | 1.0020 | near-lossless |
| W6 + act_order | 7.95 | 0.97977 | 0.00718 | 1.0109 | near-lossless |
| W5 + act_order | 7.13 | 0.96170 | 0.02540 | 1.0100 | lossy |
| W4 + act_order | 6.30 | 0.92511 | 0.09520 | 1.0250 | lossy |

**Nothing below ~8 bits passes.** Mixed-precision allocation (Shapley sensitivity over 112
groups + ILP) **did not beat uniform** at any budget. So 1 bit requires *training*, not rounding —
which is the whole reason Part 2 exists.

Two solver traps worth repeating, both of which would have produced wrong conclusions:

1. **Raw Shapley marginals are unusable.** ~8% came out negative (physically impossible), and
   the ILP harvested exactly those: predicted KL **−0.114**, measured **+0.126** — worse than
   uniform W5 while spending 0.84 more bits/weight. Fixed by clamping at zero plus an isotonic
   monotone-in-bitwidth projection: 0.126 → 0.0118 at identical budget.
2. **Shapley underestimates combined damage 2.5–3.4x.** Errors compound across groups rather
   than adding. Always materialize and measure.

Full write-up: [`artifacts/.../reports/final_report.md`](artifacts/slq_bridge_20260726_094500/reports/final_report.md)

---

## Part 2 — Progressive binarization

Instead of snapping weights onto the quantizer, the sign function is annealed into
([BinaryLLM](https://arxiv.org/abs/2508.06974)):

```
F(x, t) = tanh(t·x) / tanh(t),        x = w / s_g
t(c)    = 1.3·exp(0.22·c) − 1.3
```

`t = 0` makes `F` the **exact identity**, so phase 0 *is* the original model; `t → ∞` gives
`s_g·sign(w)`. The surrogate is used consistently in forward **and** backward — no detached
straight-through estimator below the final phase.

**Verified, not assumed** — `test_binary_qat.py`, 59 gates:

| gate | result |
|---|---|
| phase 0 reproduces BF16 | **max \|Δlogit\| = 0.000e+00** over the full 1.72B model |
| hard phase == deployment quantizer | exact |
| checkpoint round-trip | exact |
| weight tying survives conversion / optimizer step / checkpoint | shared object, equal values |
| bpw accounting | 1.125 quantized, 1.126071 whole, 242.2 MB |
| analytic vs numerical gradient | ≤1.3e-9 relative at every phase probed |

Two results worth extracting:

- **`absmean` is the least-squares optimal binary scale.** Minimising `Σ(wᵢ − s·sign wᵢ)²` gives
  `s = mean|w|`. So the paper's "binary-aware init" is already satisfied in closed form per group,
  and the learnable scale starts at its optimum — which is why phase-0 identity survives.
- **Learnable scales cost zero stored bits.** The per-row scale folds into the FP16 group scales;
  the per-input scale folds into whatever produced the activation (`a·(attn@V) = attn@(V·a)`,
  `a·(silu(g)·u) = silu(g)·(a·u)`). Consumers of the same activation must *share* the parameter,
  or the claim is false.

---

## Part 3 — Pacing, measured

The untrained damage curve is a **cliff**, and it is not where the phase index suggests:

| phase c | t | EAR | KL |
|---:|---:|---:|---:|
| 0 | 0.000 | **1.00000** | 0.000 |
| 0.2 | 0.059 | 0.94229 | 0.065 |
| **0.5** | **0.151** | **0.35064** | 4.432 |
| 0.75 | 0.233 | 0.04714 | 9.900 |
| 2 → 20 | 0.72 → 83.7 | ~0.005 | ~11–13 |

Everything from c = 0.75 to c = 20 is the same dead model. The entire survivable range is
**c < 0.5**, i.e. 2.5% of a 20-phase schedule.

Why: expanding the map gives `F(x,t) = x + (t²/3)·x·(1−x²) + O(t⁴)`, so damage grows like **t²** —
but `t(c)` is nearly *linear* for small `c`. A phase-linear ramp crosses the whole survivable band
at constant speed and leaves it immediately.

**Fix — geometric spacing in `t`** (`--ramp logt`):

| | fraction of run below t = 0.15 |
|---|---:|
| phase-linear | 2.11% |
| geometric | **37.58%** |

Two traps found here too: **`dist_to_hard` is a useless pacing signal** (it moves 0.752 → 0.718
across the cliff while EAR collapses 1.000 → 0.351), and **the ramp is not monotone in quality**
(KL is *worse* at c = 2 than at c = 20). Weight-space smoothness ≠ behavioural smoothness.

---

## Part 4 — The 20M-token pilot

19,000 steps, 20.59M tokens, 5.6 h on 2x RTX 3090.

| model | bpw | EAR | KL | NLL ratio | top-1 |
|---|---:|---:|---:|---:|---:|
| 1-bit, **untrained** | 1.126 | 0.0025 | 11.86 | 7.75 | 0.0006 |
| 1-bit, **20M pilot** | 1.126 | **0.2718** | **4.34** | **3.21** | **0.3206** |
| *(ref)* W4 GPTQ | 6.30 | 0.9251 | 0.095 | 1.025 | — |

**107x EAR improvement over cold conversion, in the exact deployment format.** The model
survived the final snap to true ±1 (KL spiked to 1.31, recovered to ~0.71 within 1,000 steps).

**And it is not usable.** Task scores:

| benchmark | BF16 | reference 1-bit | **pilot** |
|---|---:|---:|---:|
| GSM8K | 0.8046 | 0.663 | **0.008** |
| ARC-C | 0.7875 | — | **0.063** |

ARC-C is *below* the 25% random floor because **76.7% of answers were unparseable**.

### The failure mode is diagnostic

The model kept **form** and lost **content**:

> **Q:** *Janet's ducks lay 16 eggs per day…*
> **A:** *"### Step 1: Calculate the total number of **chickens** in the farmers' market…"*

Fluent English, correct markdown, LaTeX delimiters, the teacher's "Let's solve the problem step
by step" opener — all intact. Ducks become chickens, bolts become shirts, and it loops. Formatting
tokens are high-frequency and cheap to match (hence 32% top-1); content tokens are rare and carry
the KL. **20M tokens taught it to look like the teacher, not to reason like it.**

### It had not converged

Hard-phase KL fell 0.945 → 0.712 (**25%**) and was **still descending** when the budget ran out.
This is a budget problem, not a ceiling.

---

## Part 5 — Two findings that change what comes next

### Training only repairs what you train on

`general` is the one evaluation domain with **zero coverage** in the training corpus. It began as
the *least* damaged domain and finished as the *most*:

| domain | KL untrained → trained | **damage repaired** |
|---|---|---:|
| tools | 13.47 → 2.96 | **78%** |
| code | 11.75 → 3.61 | **69%** |
| reasoning | 11.67 → 4.26 | **63%** |
| chat | 11.81 → 4.45 | **62%** |
| **general** *(uncovered)* | 10.58 → **6.43** | **39%** |

Same model, same run, same quantizer — the only difference is corpus coverage. The corpus was
63.6M tokens, **49% code, 0% general or academic prose**, while the graded suite contains ARC-C
and MMLU-Pro. Rebalancing it is the current work.

### The mechanism is not what we wrote down

We claimed training reshapes weights so within-block magnitudes flatten and information migrates
into the sign pattern. **Measured across 12,000 steps: no flattening at all.**

| | step 3,000 | step 15,000 |
|---|---:|---:|
| within-block magnitude CV | 0.7749 | 0.7748 |
| Q1_0 reconstruction error | 0.6101 | 0.6102 |
| `row_scale` spread | 0.0077 | **0.0166** (2.1x) |
| `in_scale` spread | 0.00045 | **0.00202** (4.5x) |

Weights *did* move (2–4% relative), so this is a real null result. Binarization still destroys 61%
of each weight vector's norm at the end of training. **The model does not make the rounding error
smaller — it makes the error harmless**, arranging it to cancel across the ~2,048-term output sums
and leaning on the learnable scales. Consequence: those scales are load-bearing, so the GGUF
exporter must fold them exactly and verify numerically.

---

## Cost, measured

| | |
|---|---|
| binary QAT throughput | **1,100 tok/s** on 2x 3090 (bs 4 x 384; bs 8 OOMs) |
| ~6x the GPU-hours/token of an equivalent ternary run | all 1.72B params trainable, FP32 latents, quantizer rewrites every weight each step |
| 20M tokens | 5 h |
| 500M tokens | 5.3 days |
| teacher generation | ~1,300 tok/s per GPU |

**Memory.** FP32 latents are required (BF16 rounds every update away: updates are ~1e-4 relative,
BF16 epsilon is 3.9e-3). 6.41 GB latents + 6.41 GB grads + 3.20 GB AdamW8bit = 16.02 GB, peaking
at 22.3 GB with activations — which OOMs a 24 GB card by 1.16 GB. Either split across two GPUs
(`--split-layer`) or page optimizer state to CPU (`--paged-optimizer`, frees 3.20 GB).

---

## Reproducing

```bash
# gates (seconds, CPU) and whole-model gates (one GPU)
python3 test_binary_qat.py
CUDA_VISIBLE_DEVICES=0 python3 test_binary_qat.py --full

# exclusion list -- the frozen eval splits were drawn FROM the training corpus,
# harmless for PTQ but not for QAT
python -m slq_bridge.make_train_mask --run artifacts/slq_bridge_20260726_094500

# untrained damage curve (why the pacing is geometric)
bash slq_bridge/run_binary_damage_curve.sh artifacts/slq_bridge_20260726_094500

# training
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python3 full_train_progressive.py \
  --quant binary --cache teacher_cache_v6_npy --ramp logt \
  --exclude-idx artifacts/slq_bridge_20260726_094500/splits/train_exclude_idx.npy \
  --lr 1e-5 --min-lr 5e-6 --bs 4 --max-train-len 384 \
  --split-layer 16 --dev cuda:0 --dev2 cuda:1     # or: --paged-optimizer on one card

# score a checkpoint on the frozen 5-domain splits
python -m slq_bridge.eval_binary --ckpt ckpt/binary_pilot.ckpt --phase 20 --tag mine
```

Weights, teacher caches, corpora and benchmark downloads are **not** in this repo — all are
reproducible from the code plus the recorded configs. What *is* tracked is every measurement:
`metrics_distribution.jsonl`, `metrics_task.jsonl`, `quantization.jsonl`, and `splits.jsonl`
(every source document by byte offset, which is what makes the contamination and exclusion work
checkable).

---

## Layout

```
binary_qat.py               progressive binarization: F(x,t), BinaryLinear/BinaryEmbedding,
                            scale folding, bpw accounting
ternary_qat.py              the earlier ternary arm, still runnable via --quant ternary
full_train_progressive.py   resumable QAT trainer: both arms, multi-cache, pipeline split
test_binary_qat.py          59 gates, including phase-0 bit-exactness
eval_probe.py               small generation probe used during training

slq_bridge/                 measurement package
  gptq.py quantize_gptq.py    asymmetric GPTQ, packing, bpp accounting
  make_splits.py              frozen splits + 13-gram contamination guard (self-tested)
  metrics.py runner.py        EAR / KL / NLL harness, FP32 head, bootstrap CIs
  eval_distribution.py        score a saved PTQ candidate
  eval_binary.py              score a live binary-QAT checkpoint on the same splits
  eval_tasks.py tl_gate.py    GSM8K / HumanEval+ / ARC-C / MMLU-Pro + paired bootstrap
  sensitivity.py solve_allocation.py   Shapley marginals + ILP (with rectification)
  audit_prompts.py            contamination-audit NEW material before generating it
  make_train_mask.py          exclude eval-split documents from QAT training
  analyze_block_flattening.py tests the mechanism claim (and refuted it)
  export_binary_hf.py         materialise a QAT checkpoint as a plain BF16 model

data/                       corpus construction
  teacher_selfdistill.py      teacher writes its own answers
  cache_teacher.py            top-K teacher logits -> training cache
  make_data_v*_prompts.py     prompt pools
  make_mcq_prompts.py         teacher-authored multiple choice
  reformat_mcq.py             reformat + balance answer letters

scripts/                    shell drivers
docs/                       plans, recipes, resume notes
artifacts/*/reports/        every write-up, including the failures
legacy/                     superseded experiments, kept for provenance
```

---

## Honest limitations

- **The trained model does not work yet.** GSM8K 0.008. The method is verified; the budget is not.
- **The token budget is unknown.** The pilot was still improving when it stopped, and there is no
  published figure for the reference model's budget. This needs a second pilot to extrapolate from,
  not a guess.
- **SLQ is a paper-grounded reconstruction**, not an exact reproduction — the official repository
  says code is coming soon.
- **Calibration data is teacher-generated** self-distillation text plus wikitext, matching the
  deployment distribution but not an independent pretraining sample.
- **Determinism holds for this GPU/driver/library combination only.** An accidental duplicate
  evaluation reproduced KL to 6 decimal places across two independent processes.
- **MMLU-Pro has no train split** (test 12,032 / validation 70), so its coverage is synthesised by
  topic and never drawn from the benchmark. ARC-C *train* is used the way GSM8K train already was;
  ARC-C test is never touched. A prompt-level contamination audit against all six benchmarks
  (14,836 exact hashes, 439,692 13-grams) caught 5 ARC train/test near-duplicates before use.
