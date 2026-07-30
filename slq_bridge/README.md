# slq_bridge

Measurement-first weight-only quantization bridge for the Qwen3-1.7B checkpoint at
`models/qwen3-orig`. Implements the workflow in `LOSSLESS-BRIDGE-RECIPE.md` and
`CLAUDE_OPUS_EXECUTION_PROMPT.md`. Nothing here trains: it quantizes, measures, and
reports. GPU index 2 only.

## Command surface

Names differ slightly from the ones sketched in the recipe; this is the real list.

```bash
RUN=artifacts/slq_bridge_20260726_094500

# inventory: parameter counts, 112 allocation groups, bpp cross-check table
python3 -m slq_bridge.audit_model --run $RUN

# frozen splits: 512/512/512/2048 sequences of 2048 tokens, domain-stratified,
# deduplicated and contamination-checked against the benchmark suite
python3 -m slq_bridge.make_splits --out $RUN --seed 20260726

# re-check the frozen splits against benchmarks added after they were built
python3 -m slq_bridge.audit_contamination --run $RUN

# Phase 0 gate: BF16-vs-BF16 identity + noise monotonicity + measured noise floor
CUDA_VISIBLE_DEVICES=2 python3 -m slq_bridge.metric_identity --run $RUN \
    --n-identity 64 --n-noise 16

# pre-run smoke tests (pack/dequant round-trip, bpp formula, GPTQ-beats-RTN, reload)
CUDA_VISIBLE_DEVICES=2 python3 -m slq_bridge.test_gptq

# quantize (asymmetric GPTQ, group 128, true-sequential, 512 calibration sequences)
CUDA_VISIBLE_DEVICES=2 python3 -m slq_bridge.quantize_gptq --run $RUN --bits 8 \
    --n-calib 512 [--act-order] [--damp-percent 0.01] [--tag smoke]

# distribution metrics vs the BF16 teacher
CUDA_VISIBLE_DEVICES=2 python3 -m slq_bridge.eval_distribution --run $RUN \
    --candidate w8_g128_asym --split distribution_valid --gate dl|w8_sanity

# is a low EAR the quantizer's fault? matched-magnitude random-noise control
CUDA_VISIBLE_DEVICES=2 python3 -m slq_bridge.diagnose_ear --run $RUN \
    --candidate w8_g128_asym --limit 64

# task mode: Qwen3 non-thinking sampling, seeds 43/44/45
CUDA_VISIBLE_DEVICES=2 python3 -m slq_bridge.eval_tasks --run $RUN \
    [--candidate w8_g128_asym] --label bf16_baseline

# aggregate everything measured so far
python3 -m slq_bridge.report --run $RUN

# drivers
bash slq_bridge/run_ladder.sh $RUN     # W8 act_order diag, then W6/W5/W4 + controls
bash slq_bridge/run_tasks.sh  $RUN     # BF16 baseline, then every DL-passing candidate
```

## Design decisions worth knowing

**EAR is measured over the full vocabulary.** `ear_full = sum_v min(p_teacher, p_student)`
is exactly 1.0 for identical models. The top-10-truncated variant (`ear_top10`) is
reported for SLQ-style comparability but is bounded above by the teacher's top-10 mass
(~0.98 here), so it could never clear a 0.990 gate and is never gated on.

**Logits are computed in FP32** from each model's own BF16 hidden state. A BF16 logit
near 20 has a ULP of 0.125; using the BF16 head costs 2.4x in KL resolution. Each model
uses its own head weights, so a quantized embedding/head is still measured through it.

**There is a measured noise floor.** Any weight change at all -- even single-ULP --
puts two BF16 forward passes on diverging trajectories that later layers amplify
(a 9.4e-7 relative weight change produces a 1.24e-2 relative hidden-state change).
The floor is EAR ~0.9967 / KL ~2.1e-4. Read every EAR number against it, and prefer
KL / NLL ratio / task recovery when EAR is near the floor. See
`reports/phase_0_summary.md`.

**Candidates are stored quantized, not dequantized.** `models/<candidate_id>/` holds
true b-bit packed codes plus FP16 scales and b-bit zero points, so
`serialized_bytes` is a real number rather than a formula. `load_candidate()`
rehydrates a BF16 model for evaluation. Measured bpp matches
`b + (16+b)/128` to four decimals.

**Nothing is overwritten.** JSONL artifacts are append-only, `quantize_gptq` refuses to
overwrite an existing candidate, and `common.write_report` renames any prior report to
`*.superseded_<timestamp>.json`.

## Artifact layout

```
artifacts/slq_bridge_YYYYMMDD_HHMMSS/
  splits.jsonl               one row per packed sequence, with member hashes
  splits/<split>.npy         frozen token ids
  events.jsonl               append-only progress/heartbeat log
  metrics_distribution.jsonl one row per candidate per split, plus control rows
  metrics_task.jsonl         per-seed benchmark scores
  quantization.jsonl         per-candidate bpp and runtime
  models/<candidate_id>/     packed codes, scales, zeros, meta.json
  logs/                      raw stdout per step, per-example task outputs
  reports/                   model audit, splits report, phase summaries
```
