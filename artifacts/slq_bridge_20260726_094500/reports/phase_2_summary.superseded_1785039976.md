# Phase 2 Summary: Uniform Asymmetric GPTQ Ladder

Run: `artifacts/slq_bridge_20260726_094500`  
Quantizer: asymmetric GPTQ, group size 128, static groups, 512 calibration sequences of 2048 tokens (`gptq_calib`)  
Evaluation: `distribution_valid`, 512 sequences, FP32 metric accumulation

## Ladder

| candidate | bits | act_order | damp | eff. quantized bpp | whole-model bpp | EAR | KL | NLL ratio | top-1 | DL |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---|
| `w8_g128_asym` | 8 | no | 0.01 | 8.1875 | 9.6009 | 0.99016 | 1.82e-03 | 0.99920 | 0.98861 | DL-pass |
| `w8_g128_asym_actorder` | 8 | yes | 0.01 | 8.1875 | 9.6009 | 0.99194 | 1.23e-03 | 0.99959 | 0.99065 | DL-pass |
| `w6_g128_asym` | 6 | no | 0.01 | 6.1719 | 7.9500 | 0.96960 | 1.66e-02 | 1.01239 | 0.96614 | lossy |

DL gate: EAR >= 0.99, KL <= 0.01, NLL ratio <= 1.01. W8 sanity: EAR >= 0.995, KL <= 0.002.

## Measurement floor (from Phase 0)

A 9.4e-7 relative weight change already costs EAR 0.9967 / KL 2.13e-04, because this checkpoint amplifies single-ULP weight changes into a ~1.24e-2 relative hidden-state change. EAR numbers must be read against that floor; KL, NLL ratio and task recovery carry more information near it.

## Matched-noise controls

Random noise of the same per-tensor Frobenius magnitude as the quantization error, for the same candidate:

| candidate | mean rel. weight error | GPTQ EAR | noise EAR | GPTQ KL | noise KL | verdict |
|---|---:|---:|---:|---:|---:|---|
| `w8_g128_asym` | 0.00791 | 0.99038 | 0.97623 | 1.79e-03 | 1.07e-02 | quantizer beats matched random noise |

## Task mode

Qwen3 non-thinking sampling (temperature 0.7, top_p 0.8, top_k 20, min_p 0), seeds 43/44/45, identical prompts per candidate.

| model | arc_challenge | gsm8k | humaneval_plus | mmlu_pro | mean recovery |
|---|---:|---:|---:|---:|---:|

**Blocked benchmarks:**

- `ifeval`: prompts downloaded to bench/ifeval.jsonl, but the official strict scorer needs uninstalled packages: ['langdetect', 'immutabledict', 'nltk']. Package installation needs approval, so IFEval is excluded from the frozen TL list rather than scored approximately.

## Decision

Lowest DL-passing candidate: **`w8_g128_asym`** at 9.6009 whole-model bpp (8.1875 bpp over quantized tensors, 2.06 GB serialized). EAR 0.99016 >= 0.99; KL 1.82e-03 <= 0.01; NLL 0.99920 <= 1.01.

