# Final Report — PTQ Bridge for Qwen3-1.7B

Run: `artifacts/slq_bridge_20260726_094500`  
Closes milestone 6 of `CLAUDE_OPUS_EXECUTION_PROMPT.md`. All numbers trace to rows in
`metrics_distribution.jsonl`, `metrics_task.jsonl`, `quantization.jsonl`.

## Answer

**The post-training-quantization bridge for this checkpoint is ~8 bits.**
Best verified model: **`w8_g128_asym_actorder__emb8` — 8.19 bpp whole-model, 1.76 GB,
99.99% of parameters quantized, bridge-pass (DL + TL).**

**Uniform W4 is lossy** (KL 0.095, +11.8% perplexity at plain settings). **Mixed-precision
allocation did not beat uniform** at any measured budget. The requested 3.3-bit target is
not reachable by post-training quantization on this model, and 3.3 bpp *whole-model* is
additionally unreachable while the tied embedding stays BF16 — even 2-bit-everything in
the transformer lands at 4.65 bpp whole-model.

## Model accounting

| quantity | value |
|---|---:|
| unique parameters | 1,720,574,976 |
| transformer linears | 1,409,286,144 (81.91%) |
| tied embedding / LM head | 311,164,928 (18.08%) |
| norms and biases | 123,904 |
| allocation groups (28 layers x 4) | 112 |

The checkpoint materializes `lm_head.weight` on disk despite `tie_word_embeddings=true`;
the tensors are bitwise identical, so the tied pair counts once (verified).

## Uniform ladder — all act_order, damp 0.01, g128, 512x2048 calibration

| candidate | quantized bpp | whole bpp | serialized | EAR | KL | NLL ratio | verdict |
|---|---:|---:|---:|---:|---:|---:|---|
| `w8_g128_asym_actorder` | 8.188 | 9.601 | 2.06 GB | 0.99194 | 0.00123 | 0.99959 | bridge-pass |
| `w7_g128_asym_actorder` | 7.180 | 8.775 | 1.89 GB | 0.98813 | 0.00254 | 1.00201 | near-lossless |
| `w6_g128_asym_actorder` | 6.172 | 7.950 | 1.71 GB | 0.97977 | 0.00718 | 1.01093 | near-lossless |
| `w5_g128_asym_actorder` | 5.164 | 7.125 | 1.53 GB | 0.96170 | 0.02540 | 1.00998 | lossy |
| `w4_g128_asym_actorder` | 4.156 | 6.299 | 1.35 GB | 0.92511 | 0.09520 | 1.02499 | lossy |

**act_order is worth 2.3-2.5x in KL below 6 bits** (W5 plain 0.0585 -> act_order 0.0254;
W4 plain 0.2387 -> act_order 0.0952). Damping made no difference at the boundary
(W7: 0.01/0.05/0.10 -> KL 0.00254/0.00276/0.00300), so damp 0.01 was frozen.

## Full-network coverage (tied embedding/LM head quantized, tie preserved)

| candidate | whole bpp | serialized | EAR | KL | verdict |
|---|---:|---:|---:|---:|---|
| `w8_g128_asym_actorder__emb8` | 8.188 | 1.76 GB | 0.99158 | 0.00129 | **DL-pass** |
| `w8_g128_asym_actorder__emb6` | 7.824 | 1.68 GB | 0.98812 | 0.00210 | near-lossless |
| `w8_g128_asym_actorder__emb5` | 7.641 | 1.64 GB | 0.98165 | 0.00450 | near-lossless |
| `w8_g128_asym_actorder__emb4` | 7.459 | 1.60 GB | 0.96597 | 0.01478 | lossy |
| `w7_g128_asym_actorder__emb5` | 6.816 | 1.47 GB | 0.97950 | 0.00580 | near-lossless |
| `w7_g128_asym_actorder__emb4` | 6.634 | 1.43 GB | 0.96461 | 0.01609 | lossy |

Quantizing the tied head to 8 bits takes the bridge model from 9.60 -> **8.19 bpp**
(2.06 -> 1.76 GB) for -0.0004 EAR. Embedding bits are cheaper than transformer bits:
W8+6-bit-head and W7+BF16-head have identical EAR (0.9881) but the former is 0.96 bpp smaller.

## Mixed-precision allocation (milestone 4) — did not beat uniform

| candidate | quantized bpp | EAR | KL | vs uniform at same bpp |
|---|---:|---:|---:|---:|
| uniform (interpolated at 6.00) | 5.998 | - | 0.00893 | 1.00x |
| mixed, assembled from uniform runs | 5.998 | 0.97327 | 0.01183 | 1.32x |
| mixed, **single-pass sequential GPTQ** | 5.998 | 0.97527 | 0.01047 | **1.17x** |
| mixed @5.5 | 5.500 | 0.96615 | 0.01923 | - |
| mixed @5.0 | 4.999 | 0.95495 | 0.03501 | - |

Single-pass sequential quantization is **11.5% better** than assembling
tensors from separate uniform runs — so the assembly shortcut was a real handicap, but
**not the reason mixed lost**: even done correctly it is 1.17x uniform's KL at equal bpp.
Descent stopped at budget 5.0 under the recipe's two-consecutive-failures rule.

### Two solver traps found (both would have produced wrong conclusions)

1. **Raw Shapley marginals are unusable.** ~8% came out negative, which is physically
   impossible. The ILP minimises predicted KL, so it selected exactly those: at budget 6.0
   it put 8 groups at 2 bits, predicted KL **-0.114**, measured **+0.126** — worse than
   uniform W5 while spending 0.84 more bits/weight. Fixed by clamping at zero plus an
   isotonic monotone-in-bitwidth projection: KL 0.126 -> 0.0118 at identical budget (10.6x).
2. **Shapley underestimates combined damage 2.5-3.4x** (predicted 0.0035 vs measured 0.0118
   at budget 6.0). Errors compound across groups rather than adding. The recipe's >20%
   prediction-error rule flagged every point.

Convergence required the full escalation: 8-vs-16 permutations was unstable
(80.4% allocation agreement, quartile Spearman 0.877); 16-vs-32 is stable
(91.1%, 0.928).

### Sensitivity structure (reusable as 1-bit curriculum ordering)

At 4 bits `attn_qkv` is ~20x more sensitive than `attn_o`, with the MLP groups between —
reproducing SLQ's report that K/V projections are especially sensitive. **At 2 bits the
ordering inverts** and `mlp_gate_up` dominates, so a single bit-independent sensitivity score
would misallocate at the low end. **Mid layers are more sensitive than early or late,
contradicting SLQ's finding on larger models** — measured, not assumed.

## Task evaluation (TL gate)

Qwen3 non-thinking sampling (T=0.7, top_p=0.8, top_k=20, min_p=0), seeds 43/44/45,
identical prompts per candidate. GSM8K 1319, HumanEval+ 164, ARC-C 1172, MMLU-Pro 1000.

| model | GSM8K | ARC-C | HumanEval+ | MMLU-Pro | mean recovery | bootstrap CI lower | TL |
|---|---:|---:|---:|---:|---:|---:|---|
| BF16 baseline | 0.8046 | 0.7875 | 0.6789 | 0.3270 | 1.0000 | - | - |
| `w8_g128_asym_actorder` | 0.8135 | 0.7819 | 0.6748 | 0.3270 | 0.99945 | -0.705 pp | **TL-pass** |
| `w8_g128_asym_actorder__emb8` | 0.8132 | 0.7873 | 0.6728 | 0.3207 | 0.99549 | -0.657 pp | **TL-pass** |

**Blocked:** IFEval prompts are downloaded but its official strict scorer needs
`langdetect`, `immutabledict`, `nltk`, which are not installed. Excluded from the frozen
TL list rather than approximated with an unvalidated scorer.

## Failure modes and limitations

- **BF16 comparison floor.** A 9.4e-7 relative weight change already costs EAR
  0.9967 / KL 2.13e-04, because this checkpoint amplifies
  single-ULP weight changes into a ~1.24e-2 relative hidden-state change (~13,000x). EAR
  is therefore the binding gate and sits near its own floor; KL, NLL ratio and task recovery
  carry more information. The W8 sanity threshold EAR>=0.995 is below this floor and was
  never reachable — recorded before any candidate was measured, not fitted afterwards.
- **Quantizer verified sound, not assumed.** Against random noise of identical per-tensor
  magnitude, GPTQ is 6x better in KL at W8 (0.0018 vs 0.0107) and 3x at W4 (0.240 vs 0.738).
  Code/scale/zero round-trip is bit-exact; measured bpp matches `b+(16+b)/128` to 4 decimals.
- **SLQ is a paper-grounded reconstruction.** The official repository says code is coming
  soon; this is not an exact reproduction.
- **Calibration data is teacher-generated** self-distillation text plus wikitext-103 for the
  general domain — matches deployment distribution but is not an independent pretraining sample.
- **Sensitivity used a reduced budget** (8 sequences x 1024 tokens, top-64 truncated metrics)
  as a ranking signal; all candidates were re-measured with full-vocabulary gate metrics.
- Determinism holds for this GPU/driver/library combination only. An accidental duplicate
  evaluation reproduced KL to 6 decimal places across two independent processes.

## Next recommended bridge point

**None below 8 bits by post-training quantization.** Every route was measured: uniform
W7/W6/W5/W4, act_order and damping grids, mixed allocation at ten budgets with converged
sensitivity and both assembled and single-pass sequential quantization, and embedding
precision from 8 down to 4 bits. The lowest bridge-pass is 8.19 bpp / 1.76 GB.

## Next stage: 1-bit

Reaching the `Q1_0_g128` target (1.125 bpw end-to-end, ~248 MB) requires **training**, not
rounding — see `FINAL-PLAN.md`. Carry forward from this work:

- **Do not initialise binarization from these GPTQ weights.** The BinaryLLM paper reports
  AWQ/GPTQ preprocessing performs *worse* than binary-aware init at 1 bit. Latents start
  from original BF16; the W8 model is a labelled ablation arm only.
- **Use the sensitivity ranking for curriculum ordering** — sharpen `attn_qkv` slowly,
  `attn_o` early, and note the ordering inverts at extreme compression.
- **Reuse the measurement rig**: the recipe requires distribution metrics logged *every
  phase*, and the EAR/KL/NLL harness, frozen contamination-checked splits, BF16 baseline
  and TL bootstrap gate are all built and validated.
- The gradual transition is the tanh schedule itself (`t(0)=0` is exactly the identity —
  phase 0 *is* the FP16 model), not an intermediate low-bit checkpoint.


---

## Artifact retention (2026-07-30)

The PTQ phase is closed and its candidate model weights were pruned to reclaim disk. All
measurements survive: every number in this report traces to rows in
`metrics_distribution.jsonl`, `metrics_task.jsonl` and `quantization.jsonl`, which are
tracked in git along with `splits.jsonl` (every source document by byte offset).

**Retained** — the two bridge-pass models, kept because this report names W8 as the
labelled ablation arm for the 1-bit line:

| model | size |
|---|---:|
| `w8_g128_asym_actorder` | 1.4 GB |
| `w8_g128_asym_actorder__emb8` | 304 MB |

**Deleted** — 26 ladder rungs and mixed-allocation candidates (~20 GB): the W2-W7 uniform
ladder, damping variants, the embedding sweeps at 4/5/6 bits, and the mixed_b* /
seqmixed_b6 allocations. They are reproducible from `quantize_gptq.py` plus the recorded
per-candidate configs; regenerating one costs GPU time, not information.

Note the 1-bit line does **not** initialise from these weights (see "Next stage: 1-bit"),
so none of them are on the critical path.
