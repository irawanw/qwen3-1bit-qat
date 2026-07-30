# Final Plan — Qwen3-1.7B to 1-bit

Wires `CLAUDE_OPUS_EXECUTION_PROMPT.md` (the measurement handoff, now largely discharged)
to the actual deliverable: **a 1-bit Qwen3-1.7B with small loss**, matching the shipped
`prism-ml/Bonsai-1.7B-gguf` format. Supersedes `PLAN-1BIT.md`.

---

## Part 1 — Status against the execution prompt's six milestones

| # | Milestone | Status | Evidence |
|---|---|---|---|
| 1 | Metric identity tests pass | **DONE** | `reports/phase_0_summary.md` — EAR 1.0, KL 0.0, top-1 100%; noise monotonicity; BF16 chaos floor measured (EAR 0.9967 / KL 2.1e-4) |
| 2 | BF16 baseline frozen | **DONE** | GSM8K 0.8046, ARC-C 0.7875, HumanEval+ 0.6789, MMLU-Pro 0.3270 (3 seeds, 170 min) |
| 3 | Uniform GPTQ ladder W8/W6/W5/W4 | **DONE** | 11 candidates + act_order and damping grids |
| 4 | If W4 fails, mixed bit allocation | **PARTIAL — deliberate, see Part 2** | W4 did fail (+11.8% ppl) |
| 5 | Task eval only for DL-passing candidates | **DONE** | W8 and W8+emb8 evaluated; both **bridge-pass** |
| 6 | Final report | **PENDING — Stage A** | phase summaries exist; consolidated report not yet written |

### Measured result (the boundary the prompt asked for)

| candidate | whole-model bpp | serialized | EAR | KL | NLL ratio | verdict |
|---|---:|---:|---:|---:|---:|---|
| W8 + act_order | 9.60 | 2.06 GB | 0.9919 | 1.2e-3 | 0.9996 | **bridge-pass** |
| **W8 + act_order + 8-bit tied head** | **8.19** | **1.76 GB** | 0.9916 | 1.3e-3 | 0.9991 | **bridge-pass** (99.99% coverage) |
| W7 + act_order | 8.78 | — | 0.9881 | 2.5e-3 | 1.0020 | near-lossless |
| W6 + act_order | 7.95 | — | 0.9798 | 7.2e-3 | 1.0109 | near-lossless |
| W5 | 7.12 | — | 0.9422 | 5.8e-2 | 1.0330 | lossy |
| W4 | 6.30 | — | 0.8881 | 2.4e-1 | 1.1178 | lossy |

TL gates (paired per-example bootstrap, 10k resamples, identical prompts/seeds):
- `w8_g128_asym_actorder`: mean recovery 0.99945, worst 0.9928, CI lower bound **-0.705 pp** → TL-pass
- `w8_..._emb8`: mean recovery 0.99549, worst 0.9806, CI lower bound **-0.657 pp** → TL-pass

Frozen quantizer config (selected on distribution metrics only, never benchmark scores):
**asymmetric GPTQ, group 128, static groups, act_order=true, damp 0.01, 512x2048 calibration.**

**Answer to the prompt's question:** the post-training-quantization boundary for this
checkpoint is **~8 bits** (8.19 bpp whole-model, bridge-pass). Uniform W4 is lossy. This
bounds *rounding a finished model*; it says nothing about what training can reach, and is
the reason Part 3 is training-based.

---

## Part 2 — Deliberate deviations from the execution prompt

Each deviation is recorded here rather than silently taken.

1. **Milestone 4 (mixed allocation / ILP) is reduced to its sensitivity pass.**
   The full ILP produces a mixed-precision *PTQ model* at 4-5 bpp. That model is not on
   the path to 1-bit, and the recipe forbids using GPTQ-compensated weights as the binary
   initialization ("Do not bake GPTQ-compensated weights into the only 1-bit
   initialization"). What *is* useful is the byproduct — per-group sensitivity ranking,
   which the recipe names as legitimate input: "use the bridge allocation to order or gate
   the curriculum." So: **run the sensitivity estimation, skip the ILP and materialization.**

2. **The tuning grid ran at W7, not W4.** The recipe prescribes a W4 grid because it
   expected the boundary there. The measured boundary is between 7 and 8 bits, so tuning at
   W4 would have optimized a configuration far from the operating point.

3. **W5/W4 act_order points were skipped.** The recipe's own stop rule ("stop descending
   after two consecutive candidates fail badly, EAR < 0.97 or KL > 0.03") fired at W6 and W5.

4. **Full-vocabulary EAR is the gated metric**, with top-10 EAR reported alongside. A
   top-10-truncated EAR is bounded above by the teacher's top-10 mass (~0.98 here) and
   could never clear a 0.990 gate even for two identical models.

5. **Logits are computed in FP32** from each model's own BF16 hidden state — measured to
   give 2.4x better KL resolution than a BF16 head, with identity still exact.

6. **IFEval is excluded** from the TL list: prompts downloaded, but the official strict
   scorer needs `langdetect`, `immutabledict`, `nltk`, which are not installed. Logged as a
   blocker per the prompt's instruction rather than approximated.

---

## Part 3 — The 1-bit main line

The execution prompt gates this work on the boundary being measured ("Only after that
boundary is known should anyone continue toward 1-bit"). **That gate is now satisfied.**

### Target (from the shipped reference, `prism-ml/Bonsai-1.7B-gguf`)

```
format    Q1_0_g128 : 1 sign bit/weight, one FP16 scale per 128, symmetric (no zero point)
precision 1.125 bpw  = 1 + 16/128
coverage  end-to-end : embeddings + attention + MLP + LM head
footprint ~248 MB    (BF16 original: 3.44 GB)
bar       GSM8K 66.3 (reported)
```

### Method (BinaryLLM, per the recipe's handoff section)

```
F(x, t) = tanh(t*x) / tanh(t)        identical in forward AND backward
t(c)    = 1.3 * exp(0.22*c) - 1.3    c = 0..19  (20 phases)
```

`t(0) = 0` makes `F` the exact identity — **phase 0 is the unmodified FP16 model**
(verified numerically: relative distance 0.0000). Phase 19 has `t = 83.7`, where `F` is
`sign(x)` to within 0.056. The ramp *is* the bridge; there is no intermediate checkpoint,
and nothing is rounded abruptly.

Also required: binary-aware init (per-input-channel scale learned ~50 steps with weights
frozen), analytical abs-mean scale plus a learnable scale mergeable at inference, latents
from **original BF16**, and distribution metrics logged **every phase, not only loss**.

### What already exists vs what must be written

| component | status |
|---|---|
| resumable training loop, atomic ckpt, signal handling, RNG state | `full_train_progressive.py` — **exists** |
| blended KL + CE objective (distill-only degenerates into `<think>` spam) | **exists**, hard-won |
| layer-swap machinery, group-128 absmean scaling | `ternary_qat.py` / `lowbit_qat.py` — **exists** |
| teacher distillation path + 39 GB top-50 cache | `cache_teacher.py` — **exists** |
| distribution metrics for per-phase logging | `slq_bridge/` — **exists** |
| frozen splits, BF16 baseline, TL gate | **exists** |
| `F(x,t)` tanh binarization, consistent fwd/bwd | **MISSING** (`grep tanh *.py` -> nothing) |
| 20-phase `t(c)` schedule | **MISSING** (current code uses a linear alpha) |
| binary-aware init | **MISSING** |
| embedding + tied-LM-head binarization | **MISSING** (transformer linears only) |
| GGUF `Q1_0` export | **MISSING** |

The gap is one module plus wiring — not a new trainer.

### Stages

**Stage A — close out the execution prompt (~1 day, no new training)**
- A1. Per-group sensitivity pass over the 112 allocation groups -> curriculum ordering for
  binarization (which groups to sharpen last). Doubles as milestone 4's useful byproduct.
- A2. Consolidated final report: bpp, bytes, retained capability, failure modes, next
  bridge point — milestone 6.

**Stage B — binarization module (~1 day)**
- `binary_qat.py`: `BinaryLinear` / `BinaryEmbedding` with `F(x,t)` consistent in forward
  and backward; absmean + learnable per-input-channel scale; `set_phase(c)`.
- Extend coverage to embeddings and the tied LM head, preserving tying.
- Wire into `full_train_progressive.py` (keep its resumability and blended loss).
- Smoke gates before any long run:
  - phase 0 output matches BF16 to metric-floor precision (identity check),
  - 2 layers binarized -> loss recovers within a few hundred steps,
  - checkpoint save/load round-trip exact,
  - weight tying survives binarization,
  - bpp accounting reports exactly 1.125.

**Stage C — progressive run (3.6-9.4 days on GPU 2; see constraints)**
Global batch 128 x 2048 = 262,144 tokens/step, AdamW, cosine 1e-4 -> 2e-6, wd 0.1.
Per-phase EAR/KL/NLL logging. **A metric cliff between phases means stop, slow the ramp in
that region, resume — do not push through.**

**Stage D — export and verify (~1-2 days)**
GGUF `Q1_0_g128` writer + llama.cpp load. Gate: ~248 MB and in-framework scores reproduce.

**Stage E — final evaluation**
Full suite, 3 seeds, vs the frozen BF16 baseline. Report whole-model bpp, serialized bytes,
per-benchmark recovery, paired bootstrap CIs, and comparison to the reference model.

---

## Part 4 — Constraints and open decisions

### Hard constraint in force: GPU 2 only

The execution prompt states "Use GPU index `2` only unless the user explicitly changes
that", and makes needing another GPU a **stop rule**. Throughput measured at
**3,218 tok/s** on one 3090 (bs=2, seq 2048, AdamW fused, gradient checkpointing, 18.2 GiB):

| tokens | GPU 2 only | with GPUs 0+2+3 (needs explicit approval) |
|---:|---:|---:|
| 1.0 B | 3.6 days | 1.2 days |
| 2.6 B | 9.4 days | 3.1 days |
| 5.2 B | 18.7 days | 6.3 days |

GPU 1 is running an unrelated job (19 GB) and is not counted.

### Disk: 61 GB free (94% full)

| reclaimable | size | note |
|---|---:|---|
| 10 abandoned `.ckpt` files | 80 GB | the prompt forbids resuming all of these |
| `teacher_cache_v6.npz` | 41 GB | duplicated by `teacher_cache_v6_npy/` (39 GB) |

Training checkpoints for a 1.7B model with optimizer state are ~20 GB each.

### Data: 66 M tokens on hand

`corpus_v5.jsonl` is ~66 M tokens; a 1 B-token run is 16 epochs over it. Options:
- **Online teacher** — load BF16 teacher beside the student (18.2 + 3.4 = 21.6 GB, fits in
  24 GB). Removes both the data ceiling and any need to build a new cache. Allows fresh
  data at full 2048-token length.
- **Cached teacher** — no teacher in VRAM, but capped at the 235 k cached sequences at
  576 tokens.

### Decisions needed before Stage C

1. GPU allocation — GPU 2 only (prompt-compliant) or GPUs 0+2+3 (3x faster, needs approval).
2. Disk reclamation — delete abandoned checkpoints / duplicate cache, or work within 61 GB.
3. Teacher mode — online vs cached.
4. Data — acquire a larger corpus, or run multiple epochs over `corpus_v5`.
5. IFEval — install `langdetect`, `immutabledict`, `nltk`, or keep it excluded.

---

## Part 5 — Rules carried forward

- Never quote PTQ degradation as evidence about what training can achieve.
- Always report **whole-model** bpp and real serialized bytes. `Q1_0_g128` end-to-end is
  1.125 bpw; a 1-bit transformer with a BF16 embedding would be 3.82 bpw — *worse* than
  the 3.3 waypoint. The distinction is the whole point of the accounting.
- Latents start from original BF16. GPTQ-compensated init is a labelled ablation arm only.
- `lossless` only ever with a suffix: DL-pass / TL-pass / bridge-pass, else near-lossless
  or lossy.
- Append-only artifacts; never overwrite prior evidence.
- Log distribution metrics every phase, not just loss.
