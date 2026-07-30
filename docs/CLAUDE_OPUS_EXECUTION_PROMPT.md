# Claude Opus Execution Prompt: Qwen3-1.7B Lossless Quantization Bridge

You are taking over `/home/green-gpu/bonsai-pilot`.

Your job is not to continue the old 1-bit training run. Your first job is to prove, with measurements, the lowest weight-only quantization level that is statistically lossless for this exact Qwen3-1.7B checkpoint. Only after that boundary is known should anyone continue toward 1-bit.

Read this file first, then read `LOSSLESS-BRIDGE-RECIPE.md` completely. Treat that recipe as the source of truth. This prompt is the operational handoff.

## Hard Constraints

- Use GPU index `2` only unless the user explicitly changes that.
- Do not resume `progressive_train.ckpt`, `progressive_train_v2.ckpt`, `progressive_gate.ckpt`, `bridge_binary_mixed_overnight.ckpt`, or any old alpha/q1 checkpoint.
- Do not run long 1-bit training before the q3/q4 lossless boundary is measured.
- Do not call the current `qmixcal` result "lossless". It failed full eval:
  - BF16 teacher: GSM8K `146/200 = 73.0%`, HumanEval `33/40 = 82.5%`.
  - qmixcal: GSM8K `107/200 = 53.5%`, HumanEval `29/40 = 72.5%`.
  - alpha-0.25 healed: GSM8K `38/200 = 19.0%`, HumanEval `6/40 = 15.0%`.
- The word `lossless` is allowed only with a suffix:
  - `DL-pass`: distribution gate passes.
  - `TL-pass`: task gate passes.
  - `bridge-pass`: both gates pass.
  - Otherwise use `near-lossless` or `lossy`.
- All experiment outputs must be append-only and reproducible. Never overwrite prior evidence without preserving the previous artifact.

## Ground Truth From Research

The important correction is that the SLQ paper does not mean "all models are lossless at 3.3 bits."

SLQ reports task-lossless points like:

| Model | SLQ-TL effective bits | Average recovery |
|---|---:|---:|
| Qwen3.5-27B | 3.30 | 0.991 |
| Qwen3-32B | 3.59 | 0.996 |
| Llama-3.3-70B | 3.59 | 0.991 |
| Qwen3-8B | 4.72 | 1.003 |

Qwen3-1.7B was not tested. The Qwen3.5-27B 3.30-bit number is not a universal whole-model number; it averages over a quantized subset while other components remain BF16. For Qwen3-8B, uniform W4 GPTQ was only `0.976` average recovery, while mixed SLQ at 4.72 bits reached `1.003`. Therefore the correct plan is to search downward from safe precision, not force 3.3 bits first.

Relevant sources:

- SLQ: https://arxiv.org/html/2605.02404v1
- GPTQ: https://arxiv.org/abs/2210.17323
- BinaryLLM/progressive binary training: https://arxiv.org/html/2508.06974v1
- Low-Bit Quantization Favors Undertrained LLMs: https://arxiv.org/abs/2411.17691
- SpQR: https://arxiv.org/abs/2306.03078
- AWQ: https://arxiv.org/abs/2306.00978
- OmniQuant: https://arxiv.org/abs/2308.13137
- AutoRound/SignRoundV2: https://arxiv.org/abs/2512.04746
- AutoRound repo: https://github.com/intel/auto-round
- Bonsai whitepaper: `/home/green-gpu/.claude/jobs/c164df6d/tmp/1-bit-bonsai-8b-whitepaper.pdf`

## Current Code Diagnosis

The current files are useful for reference, but they are not an SLQ implementation:

- `lowbit_qat.py` uses symmetric q3/q4/q1 fake quant and a global linear alpha bridge.
- `eval_lowbit_flow.py` runs exploratory teacher/qmix/q1/healed evals.
- `train_bridge_binary.py` runs qmix-to-q1 training.
- `teacher_cache_v6_npy` is a usable short-calibration cache with shape roughly `(235008, 576, 50)`. It stores teacher top-50 values after full-vocab log-softmax.

The current qmix implementation quantizes 1,409,286,144 transformer-linear parameters and leaves the tied embedding/head FP16. That means its whole-model bpp is much higher than the q3/q4 label implies.

Do not try to "fix" the failed qmix-to-q1 run first. Build the measurement harness and PTQ ladder first.

## Objective

Create and execute a reproducible `slq_bridge` workflow with these milestones:

1. Metric identity tests pass.
2. BF16 baseline is frozen.
3. Uniform asymmetric GPTQ ladder is measured at W8/W6/W5/W4.
4. If uniform W4 fails, implement mixed bit allocation and search down from safer budgets.
5. Only candidates that pass distribution gates go to expensive full task eval.
6. Write a final report with bpp, retained capability, failure modes, and the next recommended bridge point.

## Required Artifact Layout

Create a new run directory:

```text
artifacts/slq_bridge_YYYYMMDD_HHMMSS/
```

Inside it, keep at least:

```text
manifest.json
splits.jsonl
events.jsonl
metrics_distribution.jsonl
metrics_task.jsonl
allocations/
models/
logs/
reports/
```

Every candidate row must include:

```json
{
  "candidate_id": "...",
  "base_model": "...",
  "quantizer": "...",
  "nominal_quantized_bpp": 0.0,
  "effective_quantized_bpp": 0.0,
  "effective_whole_model_bpp": 0.0,
  "serialized_bytes": 0,
  "embedding_policy": "...",
  "group_size": 128,
  "bits": "...",
  "calib_split": "...",
  "eval_split": "...",
  "ear_top10": 0.0,
  "kl_top10": 0.0,
  "nll_ratio": 0.0,
  "top1_agreement": 0.0,
  "task_scores": {},
  "status": "DL-pass|TL-pass|bridge-pass|near-lossless|lossy|failed",
  "runtime_seconds": 0,
  "peak_vram_mb": 0
}
```

## Implementation Requirements

Implement a small package or scripts under `slq_bridge/`. Prefer readable, testable scripts over large monoliths.

Minimum command surface:

```bash
CUDA_VISIBLE_DEVICES=2 python3 -m slq_bridge.make_splits \
  --model /home/green-gpu/bonsai-pilot/models/qwen3-orig \
  --cache /home/green-gpu/bonsai-pilot/teacher_cache_v6_npy \
  --out artifacts/slq_bridge_YYYYMMDD_HHMMSS \
  --seed 20260726

CUDA_VISIBLE_DEVICES=2 python3 -m slq_bridge.metric_identity \
  --model /home/green-gpu/bonsai-pilot/models/qwen3-orig \
  --splits artifacts/slq_bridge_YYYYMMDD_HHMMSS/splits.jsonl \
  --out artifacts/slq_bridge_YYYYMMDD_HHMMSS

CUDA_VISIBLE_DEVICES=2 python3 -m slq_bridge.quantize_gptq \
  --model /home/green-gpu/bonsai-pilot/models/qwen3-orig \
  --run artifacts/slq_bridge_YYYYMMDD_HHMMSS \
  --bits 8 \
  --group-size 128 \
  --asymmetric \
  --calib-split gptq_calib

CUDA_VISIBLE_DEVICES=2 python3 -m slq_bridge.eval_distribution \
  --teacher /home/green-gpu/bonsai-pilot/models/qwen3-orig \
  --candidate artifacts/slq_bridge_YYYYMMDD_HHMMSS/models/w8_g128_asym \
  --run artifacts/slq_bridge_YYYYMMDD_HHMMSS \
  --split distribution_valid
```

The exact CLI can differ if necessary, but the workflow must remain explicit and reproducible. Update this prompt or the run README if you change command names.

## Phase 0: Metric Harness

Before quantization, run BF16 against itself using two independent loads.

Expected:

- EAR near `1.0`.
- KL `< 1e-6` with FP32 metric accumulation.
- Top-1 agreement `100%` except documented nondeterministic ties.
- NLL ratio near `1.0`.

Then perturb one middle-layer tensor with controlled Gaussian noise and confirm EAR decreases and KL increases monotonically.

Stop if this fails. Do not quantize until metric identity is correct.

## Phase 1: Freeze BF16 Baseline

Run the exact base checkpoint through the final distribution harness and task harness.

Base model path expected:

```text
/home/green-gpu/bonsai-pilot/models/qwen3-orig
```

If the path is missing, locate the model under `/home/green-gpu` and record the actual path in `manifest.json`.

For task eval, use Qwen3 non-thinking sampling unless the user explicitly asks for thinking mode:

```text
enable_thinking = false
temperature = 0.7
top_p = 0.8
top_k = 20
min_p = 0
seeds = [43, 44, 45]
```

Full final suite should include GSM8K, HumanEval+/EvalPlus, ARC-Challenge, IFEval, and MMLU-Pro or a frozen MMLU subset. If a benchmark dependency is unavailable, log that as a blocker and still complete distribution metrics.

## Phase 2: Uniform GPTQ Ladder

Implement or use a validated asymmetric GPTQ path:

```text
weights: integer
activations: BF16
group_size: 128
bits: [8, 6, 5, 4]
calibration: 512 samples
sequence length: 2048 preferred, 576 allowed only for short-calibration
```

Run W8 first as a sanity check. W8 should be nearly identical to BF16. If W8 fails badly, the quantizer or eval harness is wrong.

Distribution gates:

```text
EAR >= 0.990
KL <= 0.010
NLL ratio <= 1.010
```

Task gates:

```text
Average task recovery >= 0.990
No benchmark recovery < 0.970
Paired bootstrap lower bound for absolute delta >= -1 percentage point
```

Run expensive task eval only for candidates that pass distribution gates, except BF16 baseline.

Expected whole-model bpp cross-check if tied embedding/head stays FP16:

| Transformer format | Effective transformer bpp | Effective whole-model bpp |
|---|---:|---:|
| W8 asymmetric g128 | 8.1875 | 9.601 |
| W6 asymmetric g128 | 6.1719 | 7.950 |
| W5 asymmetric g128 | 5.1641 | 7.125 |
| W4 asymmetric g128 | 4.1563 | 6.299 |

Recompute actual bpp from the materialized tensors. Do not rely only on this table.

## Phase 3: Mixed Bit Allocation

Only start this after the uniform ladder is measured.

Use candidate bits:

```text
[2, 3, 4, 5, 6, 7, 8]
```

Group modules by block:

```text
q_proj/k_proj/v_proj
o_proj
gate_proj/up_proj
down_proj
```

For Qwen3-1.7B, this should produce about 112 allocation groups if there are 28 layers. Verify from the actual config; do not assume.

Estimate sensitivity using held-out allocation calibration, then solve an ILP or a validated equivalent search. Search budgets downward:

```text
[6.0, 5.5, 5.0, 4.75, 4.5, 4.25, 4.0, 3.75, 3.5, 3.3]
```

Do not spend full eval time on 3.3 until a higher budget passes distribution gates.

For Shapley-style sensitivity:

- Start with 8 permutations.
- Increase to 16.
- Increase to 32 only if the chosen allocation is unstable.
- Stable means at least 90% of layer-group bit assignments remain identical between 8 and 16, and distribution metric estimates rank top candidates consistently.

## Embedding And LM Head Policy

Report two variants if the transformer-only candidate passes:

1. `transformer-bridge-pass`: transformer linears quantized, tied embedding/head FP16.
2. `full-network-bridge-pass`: transformer linears plus tied embedding/head swept at 8/6/5/4 bits.

The old qmix left the tied embedding/head FP16, which made the whole-model bpp much higher. The final report must show both quantized-tensor bpp and whole-model bpp.

## Backup Plans

Use these only after the main ladder has concrete results:

1. AutoRound best W4 profile:
   - 512 calibration samples.
   - 2048 tokens when possible.
   - Around 1000 block iterations.
   - Compare against GPTQ W4 using the same distribution metrics.

2. SpQR-style sparse outlier protection:
   - Protect the most sensitive outlier weights/channels.
   - Report sparse overhead in bpp and bytes.

3. Longer calibration:
   - Increase calibration from 512 to 2048 samples.
   - Keep the test split frozen.

4. Accept a higher bridge:
   - If Qwen3-1.7B needs 4.5 or 5.0 bits to pass, report that honestly.
   - That is still valuable because the user needs a trustworthy starting point before binary healing.

## Eventual 1-Bit Direction

Do not use the current global linear alpha bridge as the main binary recipe.

If and only if the q3/q4 bridge is measured, binary work should follow BinaryLLM more closely:

- Start from BF16 latent weights or the validated bridge only as an evaluated comparison, because the BinaryLLM paper reports AWQ/GPTQ preprocessing can hurt 1-bit recovery.
- Learn per-input-channel scale for binary-aware initialization with weights frozen for about 50 steps.
- Use the smooth binarization function consistently in forward and backward:

```text
F(x, t) = tanh(t x) / tanh(t)
```

- Use about 20 phases.
- Use schedule:

```text
t(c) = 1.3 * exp(0.22 * c) - 1.3
```

- Log distribution metrics at each phase, not only loss.

This is not the current milestone. Mention it in the final report only as the next stage.

## Reporting Cadence

While running:

- Give short status updates with current phase, candidate, step, GPU memory, ETA, and latest metric.
- If a run is long, append to `events.jsonl` at least every 5 minutes.
- If a candidate fails a hard gate, stop spending GPU on that candidate and explain the exact failed metric.

At the end of each phase, write:

```text
artifacts/slq_bridge_YYYYMMDD_HHMMSS/reports/phase_N_summary.md
```

The summary must include:

- What was run.
- Exact commands.
- Hardware and runtime.
- Metrics table.
- Whether gates passed.
- What decision follows.
- Known limitations.

## Stop Rules

Stop and ask the user before continuing if:

- W8 asymmetric GPTQ fails the DL sanity gate.
- The metric identity test fails.
- GPU 2 is not available and another GPU would be needed.
- A required package install needs network/admin approval.
- A benchmark dependency requires unsafe or system-wide changes.
- Results imply the requested 3.3-bit target is not credible for this model.

Do not stop just because a candidate fails. Continue to the next planned diagnostic unless one of the stop rules applies.

## First Actions

Start with these steps:

1. Inspect the repo and current environment.
2. Read `LOSSLESS-BRIDGE-RECIPE.md`.
3. Check GPU 2 with `nvidia-smi`.
4. Verify the base model path and teacher cache exist.
5. Create the `artifacts/slq_bridge_YYYYMMDD_HHMMSS/` run directory.
6. Implement `slq_bridge` Phase 0 and Phase 1 scaffolding.
7. Run metric identity.
8. Only after identity passes, implement/run W8 GPTQ sanity.

Do not jump straight to q1, alpha training, or Hy3.

## Final Answer To User

When reporting back to the user, be direct:

- Say what passed and failed.
- Show the exact retention numbers.
- Show bpp and bytes.
- Name the next candidate to run.
- Do not claim certainty about 1-bit retention until the q3/q4 bridge has passed the gates.

