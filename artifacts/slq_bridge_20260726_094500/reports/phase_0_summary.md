# Phase 0 Summary: Metric Harness Identity

Run: `artifacts/slq_bridge_20260726_094500`
Date: 2026-07-26 | GPU: NVIDIA GeForce RTX 3090 (CUDA_VISIBLE_DEVICES=2)
torch 2.8.0+cu126 / transformers 5.7.0 / driver 580.126.09
Project commit: `9f9283fc5b07a5da77e89ba1d5fc4007da60bd09`

**Result: PASS.** Quantization is authorized to proceed.

## What was run

```bash
python3 -m slq_bridge.audit_model  --run artifacts/slq_bridge_20260726_094500
python3 -m slq_bridge.make_splits  --out artifacts/slq_bridge_20260726_094500 --seed 20260726
CUDA_VISIBLE_DEVICES=2 python3 -m slq_bridge.metric_identity --run artifacts/slq_bridge_20260726_094500 \
    --n-identity 64 --n-noise 16
```

## Model audit (recomputed, not assumed)

| Quantity | Measured |
|---|---:|
| Unique parameters | 1,720,574,976 |
| Transformer-linear parameters | 1,409,286,144 (81.91%) |
| Tied embedding / LM head | 311,164,928 (18.08%) |
| Norms and biases | 123,904 |
| Transformer linears | 196 |
| Allocation groups (28 layers x 4) | 112 |

These reproduce the recipe's accounting exactly, including the whole-model bpp
cross-check (W4 6.299, W5 7.1245, W6 7.95, W8 9.6009).

**Checkpoint finding:** this export materializes `lm_head.weight` on disk even though
`tie_word_embeddings=true`. The two tensors are bitwise identical (verified), so the
model file is 4.06 GB while the unique-parameter model is
3.44 GB. Unique-parameter accounting counts the tied tensor once.

## Frozen splits

Seed 20260726, 2048-token sequences, packed from same-domain documents
(source documents cap out near 520 tokens, so packing is required to reach the
recipe's preferred 2048-token calibration length).

| Split | Sequences | Purpose |
|---|---:|---|
| `allocation_calib` | 512 | |
| `distribution_test` | 2048 | |
| `distribution_valid` | 512 | |
| `gptq_calib` | 512 | |

Every split is domain-balanced across general, code, reasoning, chat, tools
({'chat': 409, 'code': 410, 'general': 410, 'reasoning': 410, 'tools': 409} for `distribution_test`).

Contamination: 34,297 unique documents used,
0 duplicates and 0 contaminated documents rejected.
The guard holds 1484 exact hashes and
54,289 13-grams from GSM8K-test,
HumanEval and HumanEval+. Zero hits is the expected result and not evidence the guard
works, so the guard runs a 5-case positive control before every build (verbatim,
recased/padded, and chat-embedded benchmark text must all be flagged; clean text must
not). All 5 cases pass -- recorded in `reports/splits_report.json`.
The calibration prompts derive from GSM8K **train**, which is why test contamination is nil.

## Test A: BF16 vs BF16, two independent loads

64 sequences / 131,008 teacher-forced positions.

| Metric | Measured | Required |
|---|---:|---|
| EAR (full vocabulary) | 1.0000000298 | >= 1 - 1e-6 |
| KL (full vocabulary) | 0.0e+00 | < 1e-6 |
| Top-1 agreement | 1.000000 | 100% |
| NLL ratio | 1.0000000000 | ~1.0 |

KL is exactly 0.0 and top-1 agreement is exactly 100%: two independent loads of the
same checkpoint are bitwise deterministic on this GPU. No tie nondeterminism observed.

Teacher NLL 1.4605 nats/token. Teacher top-10 mass is 0.9800,
which is why the acceptance gate uses full-vocabulary EAR: a top-10-truncated EAR is
bounded above by ~0.98 even for two identical models and could never clear a 0.990 gate.

## Test B: noise monotonicity

Gaussian noise into a single tensor, sigma relative to that tensor's weight std.

Middle layer (`model.layers.14.mlp.down_proj.weight`):

| sigma | relative dW | EAR | KL | top-1 |
|---:|---:|---:|---:|---:|
| 0.03 | 3.005e-02 | 0.995744 | 3.967e-04 | 0.99505 |
| 0.1 | 1.000e-01 | 0.991757 | 1.513e-03 | 0.99084 |
| 0.3 | 3.001e-01 | 0.977718 | 1.123e-02 | 0.97499 |
| 1 | 1.000e+00 | 0.926060 | 1.258e-01 | 0.92074 |

Last layer (`model.layers.27.mlp.down_proj.weight`):

| sigma | relative dW | EAR | KL | top-1 |
|---:|---:|---:|---:|---:|
| 0.001 | 8.388e-04 | 0.999586 | 2.659e-06 | 0.99930 |
| 0.01 | 1.014e-02 | 0.998023 | 5.947e-05 | 0.99795 |
| 0.1 | 1.000e-01 | 0.981621 | 5.141e-03 | 0.97860 |

EAR falls and KL rises monotonically in both sweeps, and the middle-layer sweep
saturates the metric (EAR 0.926 when the tensor is fully replaced by noise).

## The BF16 comparison floor (measurement resolution)

A 9.4e-7 relative weight change -- roughly single-ULP flips -- already costs
EAR 0.9967 / KL 2.13e-04. Perturbations below that point are
indistinguishable from each other. This was initially mistaken for a broken
monotonicity test; it is not. Two independent checks establish it as real:

1. **It scales with remaining depth.** Same perturbation at layer 2 / 14 / 27 gives
   KL ~8e-4 / ~5e-4 / ~5e-5 (BF16-head measurement). Error amplification through the
   remaining layers predicts exactly this; a metric bug would not.
2. **The hidden states really do diverge.** A 9.4e-7 relative weight change produces a
   1.24e-2 relative change in the final hidden state -- about 13,000x amplification.

**Harness change this motivated:** the lm_head projection is now computed in FP32 from
each model's own BF16 hidden state. A BF16 logit near 20 has a ULP of 0.125, which
injects rounding noise into every probability. Switching the head to FP32 moved the
floor from EAR 0.9947 / KL 5.5e-4 to EAR 0.9967 / KL 2.13e-04 -- a 2.6x gain in KL
resolution and roughly double the EAR headroom. Identity remains exact.

**Consequence for the gates, stated before any candidate is measured:**

| Gate | Threshold | Floor | Headroom |
|---|---:|---:|---|
| DL KL | <= 0.010 | 2.13e-04 | 47x |
| DL EAR | >= 0.990 | 0.9967 | 0.0033 of EAR budget |
| W8 sanity EAR | >= 0.995 | 0.9967 | 0.0017 |
| W8 sanity KL | <= 0.002 | 2.13e-04 | 9.4x |

The KL gates have comfortable room. The EAR gates do not: the floor sits only 0.0033
above the DL threshold and 0.0017 above the W8 sanity threshold, and the floor was
measured by perturbing *one* mid-network tensor, whereas quantization perturbs all 196
including layer 0 where amplification is largest. So a W8 EAR slightly under 0.995 would
be evidence about this model's numerical chaos, not necessarily a broken quantizer, and
the KL/NLL metrics should be given more weight in that diagnosis. Thresholds are not
being moved -- this is recorded now so the interpretation cannot be fitted after seeing results.

## Decision

Phase 0 gates pass. Proceed to Phase 1/2: freeze the BF16 task baseline and run the
uniform asymmetric GPTQ ladder starting with the W8 sanity point.

## Known limitations

- Packed calibration sequences concatenate independent same-domain documents. Cross-document
  attention is identical for teacher and candidate, so it cannot bias the comparison.
- The calibration corpus (`corpus_v5.jsonl`) is teacher-generated self-distillation text;
  the general-text domain is wikitext-103. This matches deployment distribution but is not
  an independent pretraining sample.
- Determinism is established for this GPU/driver/library combination only.
- ARC-Challenge, IFEval and MMLU-Pro data are not present locally; see Phase 1 for status.
