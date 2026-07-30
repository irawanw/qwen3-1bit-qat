# Qwen3-1.7B Lossless-Bridge Recipe

Status: execution specification, not yet implemented end to end  
Hardware target: one RTX 3090, CUDA device index 2  
Primary milestone: find the minimum weight-only precision that is statistically lossless for this exact Qwen3-1.7B checkpoint  
Later milestone: use the validated measurements to design 1-bit training; do not start that training from this document

## Decision in one paragraph

Do not resume the current qmix-to-binary run. First reproduce a defensible lossless weight-only model. Start with asymmetric GPTQ at uniform W8, W6, W5, and W4 using group size 128 and 512 representative calibration samples. Measure teacher-forced EAR, KL divergence, NLL, and top-1 agreement on a separate held-out set. If uniform W4 is not lossless, build a non-uniform allocation over 2 through 8 bits using per-group sensitivity and an ILP, starting near 6 bits and searching downward. Run the expensive benchmark suite only on the BF16 baseline and candidates that pass the distribution gate. The accepted bridge is the lowest-bit candidate that passes both the distribution and task gates, not an arbitrarily forced 3.3-bit model.

## What the papers actually establish

1. In SLQ, "lossless" is statistical, not bit-exact. Task-lossless (TL) means aggregate benchmark accuracy remains within natural sampling variation. Distribution-lossless (DL) is stricter and targets nearly identical next-token distributions, measured with expected acceptance rate (EAR). See [Statistically-Lossless Quantization of Large Language Models](https://arxiv.org/html/2605.02404v1).

2. The paper does not claim that every model is lossless at 3.3 bits. Its reported TL operating points are:

   | Model | SLQ-TL effective bits | Average recovery |
   |---|---:|---:|
   | Qwen3.5-27B | 3.30 | 0.991 |
   | Qwen3-32B | 3.59 | 0.996 |
   | Llama-3.3-70B | 3.59 | 0.991 |
   | Qwen3-8B | 4.72 | 1.003 |

   Its DL operating points are 4.98 to 6.55 bits. Qwen3-1.7B was not tested. The paper also footnotes the Qwen3.5-27B number: 3.30 bits is averaged over its quantized MLP and linear-attention input/output subset, while remaining layers stay BF16. Therefore, 3.3 bits is a search point, not a justified whole-model promise.

3. The SLQ recipe uses weight-only asymmetric integer quantization, group size 128, GPTQ, 512 calibration samples, candidate bitwidths `{2,3,4,5,6,7,8}`, multi-bitwidth sensitivity, and optimized layer-wise allocation. It does not use a manually chosen symmetric q3/q4 map.

4. The paper's Qwen3-8B uniform asymmetric W4 baseline recovered 97.6% on average, while its mixed 4.72-bit TL model recovered 100.3%. This directly shows why "W4 should be lossless" cannot be assumed even for a larger Qwen3 model.

5. Smaller and heavily trained models are often less tolerant of low-bit PTQ. [Low-Bit Quantization Favors Undertrained LLMs](https://arxiv.org/abs/2411.17691) reports greater quantization-induced degradation for smaller, extensively trained models. [SpQR](https://arxiv.org/abs/2306.03078) likewise identifies 1B to 10B models as a difficult 3-to-4-bit regime and protects sparse outliers to obtain near-lossless results.

6. The official [SLQ repository](https://github.com/IST-DASLab/SLQ) currently says that code is coming soon. Any implementation made now is a paper-grounded reconstruction, not an exact official reproduction. This limitation must remain in the final report.

7. The Bonsai whitepaper specifies the deployed 1-bit format and benchmark results, but says its recovery method is proprietary. It does not publish a reproducible healing recipe. It is evidence that the end result is possible, not instructions for reproducing it.

## Current project diagnosis

The current `qmixcal` result is useful as an exploratory baseline, but it is not SLQ and must not be labeled 3.3-bit lossless quantization.

| Property | Current qmixcal | Required lossless experiment |
|---|---|---|
| Quantizer | Symmetric clipping/RTN heuristic | Asymmetric GPTQ or a validated stronger quantizer |
| Bit allocation | Fixed q4 for attention/down and q3 for gate/up | Sensitivity-selected 2-to-8 bits per group |
| Calibration | 128 sequences x 128 tokens | 512 representative sequences, preferably 2048 tokens |
| Search metric | Activation-weighted local MSE | End-to-end EAR and KL, plus task recovery |
| Allocation solver | None | ILP or validated evolutionary search |
| Evaluation | Greedy, 200 GSM8K and 40 HumanEval at most | Frozen full tasks, recommended sampling, 3 seeds |
| Coverage | 196 transformer linears | Coverage stated explicitly, including embedding/head policy |

Exact current footprint accounting:

- Unique model parameters: `1,720,574,976`.
- Quantized transformer-linear parameters: `1,409,286,144` (`81.91%`).
- FP16 tied embedding/LM-head tensor: `311,164,928` parameters (`18.09%`).
- qmixcal effective precision over quantized linears: `3.625 bpp`, including one FP16 scale per group of 128.
- qmixcal effective precision over the whole model: `5.864 bpp`, because the tied embedding/head remains FP16.

The current full BF16 evaluation is `146/200 = 73.0%` on GSM8K and `33/40 = 82.5%` on HumanEval. These are useful regression numbers, but they are not sufficient to establish statistical losslessness.

The completed qmixcal evaluation is `107/200 = 53.5%` on GSM8K and `29/40 = 72.5%` on HumanEval. Relative to BF16, that is 73.3% GSM8K retention and 87.9% HumanEval retention, with mean recovery 80.6%. The earlier 20-question tie was sampling noise; qmixcal is not TL-pass.

The alpha-0.25 trained model scored `38/200 = 19.0%` on GSM8K and `6/40 = 15.0%` on HumanEval. That run has already failed the bridge criterion and must not be resumed.

## Non-negotiable definitions

Every report must provide all three sizes below. Reporting only nominal bits is prohibited.

1. `nominal_quantized_bpp`: integer code bits averaged only over quantized tensors.
2. `effective_quantized_bpp`: code bits plus scale and zero-point metadata averaged over quantized tensors.
3. `effective_whole_model_bpp` and actual serialized bytes: all quantized tensors, FP16/BF16 tensors, metadata, alignment, tokenizer-excluded model file size.

For asymmetric integer quantization with a 16-bit scale and a `b`-bit zero point per group of 128, use:

```text
effective_group_bpp(b) = b + (16 + b) / 128
```

This gives 4.15625 bpp for nominal W4, matching the SLQ paper's accounting. If the implementation stores a wider zero point, report the real width instead of using this formula.

The following labels are allowed:

- `DL-pass`: held-out EAR, KL, and NLL gates pass.
- `TL-pass`: full task-recovery gate passes.
- `bridge-pass`: both DL and TL pass, with reproducible artifacts.
- `near-lossless`: close, but at least one formal gate fails.
- `lossy`: material distribution or task degradation.

Do not use the word `lossless` without a suffix identifying the passed definition.

## Frozen data splits

Use data that contains no evaluation questions or close paraphrases. The existing 400K generated examples are not automatically valid calibration data just because they are unique.

Create four immutable splits using SHA-256 of normalized prompt text, not array position:

| Split | Size | Purpose | May affect quantization? |
|---|---:|---|---|
| `gptq_calib` | 512 sequences | GPTQ Hessian/calibration | Yes |
| `allocation_calib` | 512 sequences | Shapley/linear sensitivity | Yes |
| `distribution_valid` | 512 sequences | Hyperparameter and allocation selection | Yes, selection only |
| `distribution_test` | 2,048 sequences | Final EAR/KL/NLL claim | No |

Requirements:

- Prefer 2048 tokens per sequence. If only the current 576-token cache is available, run the first pass with 576 and mark it `short-calibration`; the production confirmation must use 2048-token samples.
- Stratify by domain: general text, knowledge, math/reasoning, code, instruction following, and tool/function examples.
- Deduplicate across all four splits and against GSM8K, HumanEval(+), ARC-Challenge, IFEval, MMLU/MMLU-Pro, and any other final benchmark.
- Store prompt hashes, source/domain, token count, and split seed in `splits.jsonl`.
- Never tune against `distribution_test` or final benchmark scores.

The existing `teacher_cache_v6_npy` has been checked: it contains 235,008 sequences at maximum length 576, and `cache_teacher.py` computes full-vocabulary `log_softmax` before storing the top-50 IDs and values. It can therefore accelerate the first `short-calibration` pass. EAR and KL use the teacher's top 10 token IDs, but student probabilities must still use the student's full-vocabulary softmax denominator. Preserve the cache as read-only and select split members by prompt hash rather than taking its first rows.

## Reproducibility manifest

Before quantizing anything, create a run directory such as:

```text
artifacts/slq_bridge_YYYYMMDD_HHMMSS/
```

Its `manifest.json` must contain:

- SHA-256 for every base-model shard, tokenizer file, dataset split, and source file.
- Base model path and exact model config.
- Git commit of this project and every external quantization library.
- Python, PyTorch, Transformers, CUDA, driver, and GPU versions.
- Quantizer parameters, group definitions, random seeds, and all exclusion rules.
- Whether embeddings, tied LM head, norms, and biases are quantized.
- Exact formula and measured serialized bytes used for bpp reporting.
- Evaluation prompts/templates, thinking mode, sampling parameters, output limits, and scorer versions.

Write append-only JSONL for experiments. One row per candidate must include allocation hash, effective bpp, EAR, KL, NLL, top-1 agreement, runtime, peak VRAM, and status. Human-readable logs are secondary.

## Phase 0: validate the metric harness

Run BF16 against itself through two independently loaded copies. Expected result:

- EAR within numerical precision of 1.0.
- KL near 0 (`< 1e-6` in FP32 metric accumulation).
- Top-1 agreement 100% except explicitly documented kernel nondeterminism.
- NLL difference near 0.

Then perturb one middle-layer tensor with controlled Gaussian noise and confirm EAR falls and KL rises monotonically with noise. This catches normalization, mask, top-K, and prompt-boundary bugs before quantization.

All metric sums and softmax/logsumexp calculations must use FP32 even if model inference uses BF16.

## Phase 1: freeze the BF16 baseline

Evaluate the exact base checkpoint once under the final harness and preserve per-example outputs, scores, token counts, and seeds.

Use two evaluation modes:

### Distribution mode

Teacher-force the same token sequences for BF16 and candidate models. Record:

- EAR over teacher top-10 probabilities.
- Truncated teacher-to-student KL over teacher top-10.
- Top-1 token agreement.
- NLL and perplexity ratio.
- Mean top-1 margin where BF16 and candidate disagree.
- Per-block normalized residual error at early, middle, and late layers for diagnostics only.

### Task mode

Use non-thinking Qwen3 sampling unless the intended deployment is thinking mode:

```text
enable_thinking = false
temperature = 0.7
top_p = 0.8
top_k = 20
min_p = 0
seeds = [43, 44, 45]
```

These are the [Qwen3 recommended non-thinking settings](https://huggingface.co/Qwen/Qwen3-30B-A3B/blob/main/README.md). Greedy decoding remains a secondary deterministic regression, not the lossless claim.

Minimum final suite:

- GSM8K: all 1,319 test problems.
- HumanEval+: all 164 problems with EvalPlus execution.
- ARC-Challenge: full validation/test split used by the frozen harness.
- IFEval: full prompt-level strict evaluation.
- MMLU-Pro or MMLU-CoT: frozen full subset and prompt format.

Use identical prompts and sampling seeds for BF16 and every candidate. Record truncations. If more than 0.5% of a task truncates, increase that task's output limit and rerun BF16 and candidate.

## Phase 2: uniform asymmetric GPTQ ladder

This is the first real quantization experiment. It is fast enough to expose implementation errors and may already find a valid bridge.

Fixed properties:

```text
weights: integer, activations: BF16
quantization: asymmetric
group_size: 128
candidate nominal bits: [8, 6, 5, 4]
calibration samples: 512
calibration sequence length: 2048 preferred
```

For this checkpoint, if the 311M tied embedding/head remains FP16, the expected effective whole-model precision before file alignment is approximately:

| Uniform transformer format | Effective transformer bpp | Effective whole-model bpp |
|---|---:|---:|
| Asymmetric W8 g128 | 8.1875 | 9.601 |
| Asymmetric W6 g128 | 6.1719 | 7.950 |
| Asymmetric W5 g128 | 5.1641 | 7.125 |
| Asymmetric W4 g128 | 4.1563 | 6.299 |

The executor must recompute these values from the materialized tensors and serialized representation; this table is a cross-check, not a substitute for measurement.

The SLQ paper says its uniform GPTQ baselines used tuned hyperparameters but does not publish the complete values. Therefore run a small W4 tuning grid on `distribution_valid`, then freeze the winning GPTQ configuration for every bitwidth:

```text
damp_percent: [0.01, 0.05, 0.10]
activation_order: [false, true]
static_groups: [true]
```

Select by highest EAR, then lowest KL, then lowest NLL. Do not select with downstream benchmark scores.

Sanity gates:

- W8 should reach `EAR >= 0.995` and `KL <= 0.002`. Failure means the harness, tensor coverage, or quantizer is wrong.
- Metrics should improve monotonically as precision rises. A large inversion is a bug until explained.
- Compare dequantized weights against the source and report per-layer output error, not only weight MSE.

If uniform W4 passes the formal gates below, skip directly to the final task evaluation. Do not build a complicated allocator when a uniform model already solves the milestone.

## Phase 3: paper-style non-uniform allocation

Run this only if uniform W4 fails or if a lower operating point is being measured.

### Grouping

Use deployment-compatible groups. For each of 28 transformer blocks, begin with four groups:

1. `q_proj + k_proj + v_proj`
2. `o_proj`
3. `gate_proj + up_proj`
4. `down_proj`

This produces 112 transformer groups. Treat the tied embedding/LM head as one additional group when testing full-network coverage. Norms and small biases remain BF16 and are accounted in whole-model bpp.

The grouping is not arbitrary. SLQ reports K/V projections as especially sensitive, early and late layers as more sensitive than middle layers, and MLP projections as generally less sensitive. The actual allocation must still come from this checkpoint's measured end-to-end sensitivity.

### Candidate cache

For every group, materialize or reproducibly regenerate GPTQ candidates at nominal bits `{2,3,4,5,6,7,8}`. Cache quantizer scales, zero points, permutations, and checksums. Never silently recompute a candidate with different calibration order.

### Sensitivity estimation

Implement the paper's multi-bitwidth Shapley procedure:

1. For each target bit `b` below the 8-bit reference, begin with all groups at 8 bits.
2. Sample a deterministic permutation of groups.
3. Switch each group from 8 bits to `b`, one at a time.
4. After every switch, measure EAR and KL on `allocation_calib`.
5. Attribute the marginal change to the switched group.
6. Average each group/bit marginal over permutations.

The paper does not publish its permutation count. Use a convergence rule instead of pretending otherwise:

- Start with 8 permutations.
- Repeat with 16 permutations.
- Continue to 32 if the top/bottom sensitivity quartiles have Spearman rank correlation below 0.90 or if candidate allocation changes by more than 10% of groups.

For a cheaper first pass, compute the paper's linear sensitivity estimate from normalized reconstruction error plus noise-injection coefficients. Use it to narrow candidate budgets, but use Shapley estimates around the final boundary because the paper reports better behavior there.

### ILP allocation

Use `scipy.optimize.milp`, already available in this environment. Let binary variable `x[m,b]` select one bitwidth for group `m`.

Constraints:

```text
sum_b x[m,b] = 1                                  for every group m
sum_m,b params[m] * effective_bpp(b) * x[m,b]
    <= requested effective bit budget
predicted_KL <= configured KL threshold
predicted_EAR >= configured EAR threshold
```

Search requested effective quantized-subset budgets in this order:

```text
[6.0, 5.5, 5.0, 4.75, 4.50, 4.25, 4.00, 3.75, 3.50, 3.30]
```

Materialize and measure every selected allocation on `distribution_valid`; Shapley/ILP predictions are advisory, not proof. Stop descending after two consecutive candidates fail badly (`EAR < 0.97` or `KL > 0.03`).

Calibrate systematic prediction error using the first materialized point, as described by SLQ. If predicted and measured KL differ by more than 20%, add a second calibration point and refit before continuing.

## Formal acceptance gates

### Distribution-lossless gate

Evaluate once on untouched `distribution_test`. A candidate is `DL-pass` only when all hold:

```text
EAR >= 0.990
KL <= 0.010 nats/token
candidate NLL <= 1.01 * BF16 NLL
top-1 agreement is reported, not hidden
no metric has a severe domain-specific tail without explanation
```

The EAR and KL thresholds follow the strict operating region discussed by SLQ. Report bootstrap 95% confidence intervals by sequence/domain. Do not move the threshold after seeing results.

### Task-lossless gate

For each benchmark `j`, compute recovery `R_j = score_quant_j / score_BF16_j`. Define average recovery as the unweighted mean over the frozen benchmark list.

A candidate is `TL-pass` only when:

```text
mean_j(R_j) >= 0.990
no benchmark R_j < 0.970
paired bootstrap 95% lower bound on the mean score delta is >= -1.0 percentage point
```

The first condition matches the SLQ paper's TL target. The second and third prevent one collapsed capability from being hidden by gains or sampling luck elsewhere.

### Bridge gate

The model is `bridge-pass` only if it passes DL and TL, has complete artifact/checksum coverage, and reproduces within tolerance in a fresh process. Select the lowest effective whole-model bpp among passing candidates. If two candidates are within 0.15 bpp, select the one with higher EAR for the later 1-bit study.

## Embedding and LM-head coverage

Standard GPTQ experiments often leave embeddings and the output head in BF16, and the BinaryLLM paper explicitly excludes them from its average-bit calculation. Bonsai, however, quantizes embeddings and the LM head. Qwen3-1.7B ties these weights, so they are one 311M-parameter tensor and about 18.1% of this model.

Use two clearly named milestones:

1. `transformer-bridge-pass`: transformer linears quantized, tied embedding/head BF16.
2. `full-network-bridge-pass`: tied embedding/head included in the precision search and full effective bpp reported.

After transformer bridge success, sweep the tied tensor at asymmetric 8, 6, 5, and 4 bits, one setting at a time, while holding the accepted transformer allocation fixed. Preserve weight tying. The lookup and output projection must use the same dequantized tensor. Accept the lowest setting that preserves the bridge gates.

Never call a 3.6-bpp transformer subset a 3.6-bpp model when the whole model is actually near 5.9 bpp.

## Backup plans

### Backup A: GPTQ W4 is close but misses the gate

Use [AutoRound/SignRoundV2](https://github.com/intel/auto-round) with asymmetric W4A16, group size 128, its `best` accuracy profile, 512 samples, 2048-token sequences, and low-memory batch size 1. AutoRound's published best profile uses 1,000 block iterations and 512 samples. Evaluate it through the exact same untouched gates. Do not compare its own built-in benchmark output to our GPTQ output.

Reason: SignRoundV2 adds sensitivity-guided allocation and optimized rounding/scales, while reporting roughly 1% production variance around 4-to-5 bits. It is a maintained, Qwen3-capable implementation and is the most practical fallback while official SLQ code is unavailable.

### Backup B: mixed scalar quantization cannot pass below 5 bits

Try sparse outlier protection inspired by [SpQR](https://arxiv.org/abs/2306.03078): identify weights causing disproportionate Hessian-weighted output error, retain only that sparse set at higher precision, and include indices/values in true bpp. Sweep outlier fractions `0.1%, 0.25%, 0.5%, 1.0%`. Select only through distribution validation.

### Backup C: local calibration passes but final tasks fail

This is calibration mismatch, not evidence that more random training is needed. Audit domain balance and contamination, expand each calibration split from 512 to 2,048 sequences, and repeat quantization/allocation. [AWQ](https://arxiv.org/abs/2306.00978) supports using activation distributions to identify salient channels; [OmniQuant](https://arxiv.org/abs/2308.13137) supports learned clipping/equivalent transformations when low-bit handcrafted parameters fail.

### Backup D: task-lossless passes but distribution-lossless fails

Keep the candidate as a TL deployment experiment, but do not use it as the preferred bridge to 1-bit. Select the next higher-bit candidate that passes DL. Small task sets can hide a distribution shift that later becomes catastrophic during progressive binarization.

### Backup E: 3.3 bits fails

Record the measured boundary and stop forcing it. For Qwen3-8B the paper itself needed 4.72 bits for TL, and Qwen3-1.7B is likely more sensitive. A valid result such as "minimum bridge-pass is 4.75 bpp" is useful science. Thirty days of healing cannot turn a failed PTQ reproduction into evidence that the original 3.3-bit claim applied to this model.

### Backup F: RTX 3090 memory pressure

- Keep only one full model on GPU.
- Run GPTQ sequentially by block and offload completed blocks/candidate weights to CPU.
- Use calibration batch size 1 with gradient disabled.
- Cache teacher top-10 or top-50 log-probabilities once; do not keep a teacher and candidate resident together.
- Accumulate EAR/KL in FP32 on CPU if needed.
- Treat OOM retry settings as part of the manifest.

## Handoff to eventual 1-bit work

The validated low-bit model is a measurement milestone and possible forward curriculum, but it must not blindly replace the BF16 latent initialization.

The [BinaryLLM progressive-training paper](https://arxiv.org/html/2508.06974v1) uses:

- A binary-aware initialization that learns per-input-channel scaling for 50 steps while pretrained weights remain frozen.
- A smooth forward and backward function `tanh(t*x) / tanh(t)`, not a detached linear interpolation between quantized tensors.
- Twenty training phases with schedule `t(c) = 1.3 * exp(0.22*c) - 1.3`.
- Analytical abs-mean scaling plus an additional learnable scale that can be merged for inference.
- Sequence length 2048, global batch 128, AdamW, cosine learning rate from `1e-4` to `2e-6`, and weight decay 0.1 in its published experiments.

Crucially, that paper reports that AWQ, GPTQ, and AWQ+GPTQ preprocessing performed worse than its binary-aware initialization at 1 bit. Therefore the later binary experiment should start latent weights from the original BF16 checkpoint, use the bridge allocation to order or gate the curriculum, and compare against a direct BinaryLLM-style schedule. Do not bake GPTQ-compensated weights into the only 1-bit initialization.

The current `BridgeBinaryLinear` uses detached q3/q1 tensors with an STE and a global linear alpha. That is not the paper's consistent progressive forward/backward method. It must be replaced or retained only as an explicitly labeled ablation.

## Required executor deliverables

The next implementation agent should create a self-contained `slq_bridge/` package with these interfaces:

```text
python -m slq_bridge.audit_model
python -m slq_bridge.make_splits
python -m slq_bridge.cache_teacher_metrics
python -m slq_bridge.quantize_uniform --bits 8|6|5|4
python -m slq_bridge.measure_distribution
python -m slq_bridge.build_candidate_cache
python -m slq_bridge.measure_sensitivity --permutations 8|16|32
python -m slq_bridge.solve_allocation --budget <effective_bpp>
python -m slq_bridge.materialize
python -m slq_bridge.eval_tasks
python -m slq_bridge.report
```

These commands do not exist yet. The executor must implement smoke tests before starting expensive runs:

- Quantize one layer and verify pack/dequant round-trip.
- BF16-vs-BF16 metric identity.
- One-sequence EAR/KL against an independent reference calculation.
- ILP toy case with a hand-checkable optimum.
- Save/reload candidate equality.
- Tied embedding/head remains tied after materialization.
- Whole-model bpp calculation matches actual serialized bytes within documented alignment overhead.

## Suggested 30-day compute budget

This is an upper budget, not a reason to keep failed jobs running.

| Work | Expected wall time on one RTX 3090 | Exit artifact |
|---|---:|---|
| Harness, split, and identity tests | 4 to 8 hours | Passing tests and manifest |
| BF16 distribution cache and frozen baseline | 6 to 18 hours | Teacher metrics and per-example outputs |
| Uniform W8/W6/W5/W4 GPTQ ladder | 6 to 24 hours | Four materialized candidates and metric rows |
| W4 GPTQ tuning grid, only if needed | 6 to 18 hours | Frozen quantizer config |
| Linear sensitivity and first ILP boundary | 12 to 36 hours | Sensitivity table and candidate allocations |
| Shapley 8/16-permutation confirmation | 2 to 7 days | Converged sensitivity database |
| Full 3-seed task evaluation per finalist | 1 to 4 days | Per-example scores and confidence intervals |
| AutoRound or SpQR fallback | 2 to 7 days | Independently gated fallback candidate |
| Reproduction in a fresh process | 4 to 12 hours | Final bridge report and checksums |

At day 7, there should be a measured uniform ladder and a credible lossless boundary estimate. At day 14, there should be either a bridge-pass candidate or a documented reason to enter one specific fallback. Reserve the remaining time for confirmation and one fallback, not for parallel uncontrolled experiments.

## Stop conditions

Stop a candidate immediately when any of the following occurs:

- W8 fails its sanity gate.
- NaN/Inf appears in weights, activations, logits, scales, or metrics.
- Allocation prediction and measured KL differ by more than 2x.
- A candidate has `EAR < 0.95` or `KL > 0.05`; no full benchmark is warranted.
- Benchmark contamination is detected.
- Effective bpp cannot be reconstructed from saved metadata and files.
- A job writes no heartbeat/JSONL metric for 15 minutes outside known quantization kernels.

No 24-hour training is authorized by this recipe. The first long-running authorization should be a measured sensitivity or full evaluation job with deterministic artifacts, not healing.

## Expected outcome, stated honestly

The best evidence-based expectation is not "3.3 bits will be lossless." It is:

- Uniform asymmetric W4 may be close but is not guaranteed to pass.
- A mixed allocation around 4.7 to 6 bits is a plausible DL/TL bridge for Qwen3-1.7B.
- A 3.3-bit TL result is worth testing only after the higher-bit pipeline is validated.
- The experiment succeeds scientifically when it finds and reproduces the true lossless boundary, even if that boundary is above 4 bits.

Only after that boundary is known should the project spend days on progressive 1-bit optimization.

## Primary references

- Helcig, Kurtic, Alistarh, [Statistically-Lossless Quantization of Large Language Models](https://arxiv.org/html/2605.02404v1), 2026.
- Tu et al., [Rethinking 1-bit Optimization Leveraging Pre-trained Large Language Models](https://arxiv.org/html/2508.06974v1), 2025.
- Frantar et al., [GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers](https://arxiv.org/abs/2210.17323), 2022.
- Ouyang et al., [Low-Bit Quantization Favors Undertrained LLMs](https://arxiv.org/abs/2411.17691), 2024.
- Dettmers et al., [SpQR: A Sparse-Quantized Representation for Near-Lossless LLM Weight Compression](https://arxiv.org/abs/2306.03078), 2023.
- Cheng et al., [SignRoundV2](https://arxiv.org/abs/2512.04746), 2025, and the [AutoRound implementation](https://github.com/intel/auto-round).
- Lin et al., [AWQ](https://arxiv.org/abs/2306.00978), 2023.
- Shao et al., [OmniQuant](https://arxiv.org/abs/2308.13137), 2023.
- Qwen Team, [Qwen3 Technical Report](https://arxiv.org/abs/2505.09388), 2025.
- PrismML, [1-bit Bonsai 8B whitepaper](https://github.com/PrismML-Eng/Bonsai-demo/blob/main/1-bit-bonsai-8b-whitepaper.pdf), 2026.
