# Phase 2 Summary: Uniform Asymmetric GPTQ Ladder

Run: `artifacts/slq_bridge_20260726_094500`  
Quantizer: asymmetric GPTQ, group size 128, static groups, 512 calibration sequences of 2048 tokens (`gptq_calib`)  
Evaluation: `distribution_valid`, 512 sequences, FP32 metric accumulation

## Ladder

| candidate | bits | act_order | damp | eff. quantized bpp | whole-model bpp | EAR | KL | NLL ratio | top-1 | DL |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---|
| `mixed_b5.5_63cd15517f1541c7` | 8 | yes | None | 5.5000 | 7.3997 | 0.96615 | 1.92e-02 | 0.99848 | 0.96211 | lossy |
| `mixed_b6_c24b796ed72b09eb` | 8 | yes | None | 5.9979 | 7.8075 | 0.91351 | 1.26e-01 | 1.01123 | 0.90845 | lossy |
| `mixed_b6_c6c06bc8c1ddbf09` | 8 | yes | None | 5.9979 | 7.8075 | 0.97327 | 1.18e-02 | 0.99800 | 0.96977 | near-lossless |
| `seqmixed_b6` | 8 | yes | 0.01 | 5.9979 | 7.8075 | 0.97527 | 1.05e-02 | 0.99981 | 0.97214 | near-lossless |
| `w8_g128_asym` | 8 | no | 0.01 | 8.1875 | 9.6009 | 0.99016 | 1.82e-03 | 0.99920 | 0.98861 | DL-pass |
| `w8_g128_asym_actorder` | 8 | yes | 0.01 | 8.1875 | 9.6009 | 0.99194 | 1.23e-03 | 0.99959 | 0.99065 | DL-pass |
| `w8_g128_asym_actorder__emb4` | 8 | yes | 0.01 | 7.4584 | 7.4590 | 0.96597 | 1.48e-02 | 0.99987 | 0.95973 | lossy |
| `w8_g128_asym_actorder__emb5` | 8 | yes | 0.01 | 7.6407 | 7.6413 | 0.98165 | 4.50e-03 | 0.99504 | 0.97796 | near-lossless |
| `w8_g128_asym_actorder__emb6` | 8 | yes | 0.01 | 7.8229 | 7.8235 | 0.98812 | 2.10e-03 | 1.00106 | 0.98594 | near-lossless |
| `w8_g128_asym_actorder__emb8` | 8 | yes | 0.01 | 8.1875 | 8.1881 | 0.99158 | 1.29e-03 | 0.99908 | 0.99022 | DL-pass |
| `mixed_b5_5bdde197c10c67e1` | 7 | yes | None | 4.9991 | 6.9894 | 0.95495 | 3.50e-02 | 1.00989 | 0.94977 | lossy |
| `w7_g128_asym` | 7 | no | 0.01 | 7.1797 | 8.7755 | 0.98418 | 4.46e-03 | 0.99885 | 0.98218 | near-lossless |
| `w7_g128_asym_actorder` | 7 | yes | 0.01 | 7.1797 | 8.7755 | 0.98813 | 2.54e-03 | 1.00201 | 0.98653 | near-lossless |
| `w7_g128_asym_actorder__emb4` | 7 | yes | 0.01 | 6.6329 | 6.6335 | 0.96461 | 1.61e-02 | 1.00237 | 0.95822 | lossy |
| `w7_g128_asym_actorder__emb5` | 7 | yes | 0.01 | 6.8151 | 6.8158 | 0.97950 | 5.80e-03 | 0.99754 | 0.97566 | near-lossless |
| `w7_g128_asym_actorder__emb6` | 7 | yes | 0.01 | 6.9974 | 6.9981 | 0.98516 | 3.46e-03 | 1.00358 | 0.98271 | near-lossless |
| `w7_g128_asym_actorder__emb8` | 7 | yes | 0.01 | 7.3620 | 7.3626 | 0.98790 | 2.58e-03 | 1.00146 | 0.98623 | near-lossless |
| `w7_g128_asym_actorder_damp0.05` | 7 | yes | 0.05 | 7.1797 | 8.7755 | 0.98751 | 2.76e-03 | 1.00047 | 0.98597 | near-lossless |
| `w7_g128_asym_actorder_damp0.1` | 7 | yes | 0.1 | 7.1797 | 8.7755 | 0.98690 | 3.00e-03 | 1.00002 | 0.98522 | near-lossless |
| `w6_g128_asym` | 6 | no | 0.01 | 6.1719 | 7.9500 | 0.96960 | 1.66e-02 | 1.01239 | 0.96614 | lossy |
| `w6_g128_asym_actorder` | 6 | yes | 0.01 | 6.1719 | 7.9500 | 0.97977 | 7.18e-03 | 1.01093 | 0.97692 | near-lossless |
| `w5_g128_asym` | 5 | no | 0.01 | 5.1641 | 7.1245 | 0.94220 | 5.85e-02 | 1.03299 | 0.93593 | lossy |
| `w5_g128_asym_actorder` | 5 | yes | 0.01 | 5.1641 | 7.1245 | 0.96170 | 2.54e-02 | 1.00998 | 0.95683 | lossy |
| `w4_g128_asym` | 4 | no | 0.01 | 4.1562 | 6.2990 | 0.88809 | 2.39e-01 | 1.11784 | 0.88057 | lossy |
| `w4_g128_asym_actorder` | 4 | yes | 0.01 | 4.1562 | 6.2990 | 0.92511 | 9.52e-02 | 1.02499 | 0.91778 | lossy |

DL gate: EAR >= 0.99, KL <= 0.01, NLL ratio <= 1.01. W8 sanity: EAR >= 0.995, KL <= 0.002.

## Measurement floor (from Phase 0)

A 9.4e-7 relative weight change already costs EAR 0.9967 / KL 2.13e-04, because this checkpoint amplifies single-ULP weight changes into a ~1.24e-2 relative hidden-state change. EAR numbers must be read against that floor; KL, NLL ratio and task recovery carry more information near it.

## Matched-noise controls

Random noise of the same per-tensor Frobenius magnitude as the quantization error, for the same candidate:

| candidate | mean rel. weight error | GPTQ EAR | noise EAR | GPTQ KL | noise KL | verdict |
|---|---:|---:|---:|---:|---:|---|
| `w8_g128_asym` | 0.00791 | 0.99038 | 0.97623 | 1.79e-03 | 1.07e-02 | quantizer beats matched random noise |
| `w4_g128_asym` | 0.12985 | 0.88924 | 0.79672 | 2.40e-01 | 7.38e-01 | quantizer beats matched random noise |

## Task mode

Qwen3 non-thinking sampling (temperature 0.7, top_p 0.8, top_k 20, min_p 0), seeds [43, 44, 45], identical prompts per candidate.

| model | arc_challenge | gsm8k | humaneval_plus | mmlu_pro | mean recovery |
|---|---:|---:|---:|---:|---:|
| `bf16_baseline` | 0.7875 | 0.8046 | 0.6789 | 0.3270 | - |
| `w8_g128_asym_actorder` | 0.7819 (R=0.993) | 0.8135 (R=1.011) | 0.6748 (R=0.994) | 0.3270 (R=1.000) | 0.9994 |
| `w8_g128_asym_actorder__tl_gate` | - | - | - | - | - |
| `w8_g128_asym_actorder__emb8` | 0.7873 (R=1.000) | 0.8132 (R=1.011) | 0.6728 (R=0.991) | 0.3207 (R=0.981) | 0.9955 |
| `w8_g128_asym_actorder__emb8__tl_gate` | - | - | - | - | - |
| `w8_g128_asym_actorder__emb8__tl_gate` | - | - | - | - | - |

**Blocked benchmarks:**

- `ifeval`: prompts downloaded to bench/ifeval.jsonl, but the official strict scorer needs uninstalled packages: ['langdetect', 'immutabledict', 'nltk']. Package installation needs approval, so IFEval is excluded from the frozen TL list rather than scored approximately.

## Decision

Lowest DL-passing candidate: **`w8_g128_asym_actorder__emb8`** at 8.1881 whole-model bpp (8.1875 bpp over quantized tensors, 1.76 GB serialized). EAR 0.99158 >= 0.99; KL 1.29e-03 <= 0.01; NLL 0.99908 <= 1.01.

