# Stage C pacing — measured, and why the default schedule was wrong

Measured 2026-07-29 on GPUs 2+3. Sources: `slq_bridge/run_binary_damage_curve.sh`,
`slq_bridge/run_binary_cliff.sh`, rows `binary_damage_c*` / `binary_cliff_c*` in
`metrics_distribution.jsonl`. All numbers are the **untrained** model — the bare
progressive quantizer applied to pretrained weights, so they are a property of the
schedule, not of any training run.

Harness validation first: **phase 0 scores EAR 1.000000 / KL 0.0 on all five frozen
domains**, confirming the identity property through the evaluation path rather than only
through the unit tests.

## The damage is a cliff, and it is not where the phase index says

| phase c | t | dist_to_hard | EAR | KL |
|---:|---:|---:|---:|---:|
| 0 | 0.0000 | 0.7518 | **1.00000** | 0.000 |
| 0.05 | 0.0144 | 0.7514 | 0.99143 | 0.002 |
| 0.1 | 0.0289 | 0.7504 | 0.98037 | 0.009 |
| 0.2 | 0.0585 | 0.7462 | 0.94229 | 0.065 |
| 0.35 | 0.1041 | 0.7349 | 0.83988 | 0.415 |
| **0.5** | **0.1512** | 0.7181 | **0.35064** | 4.432 |
| 0.75 | 0.2332 | 0.6810 | 0.04714 | 9.900 |
| 1.0 | 0.3199 | 0.6712 | 0.03159 | 11.637 |
| 1.5 | 0.5083 | 0.5527 | 0.02596 | 11.805 |
| 2 | 0.7190 | 0.4858 | 0.02316 | 13.366 |
| 4 | 1.834 | 0.3499 | 0.02198 | 11.551 |
| 6 | 3.566 | 0.2604 | 0.01077 | 11.279 |
| 10 | 10.43 | 0.1527 | 0.00552 | 11.083 |
| 14 | 26.99 | 0.0950 | 0.00537 | 11.143 |
| 17 | 53.43 | 0.0675 | 0.00488 | 11.222 |
| 20 (hard) | 83.68 | 0.0000 | 0.00254 | 11.857 |

Everything from c = 0.75 to c = 20 is the same dead model. **The entire survivable range
is c < 0.5, i.e. t < 0.15** — 2.5% of a 20-phase schedule.

Two things worth keeping:

1. **`dist_to_hard` is a bad pacing signal.** Across the cliff (c = 0 → 0.5) it moves only
   0.752 → 0.718 while EAR collapses 1.000 → 0.351. Weight-space distance and functional
   damage are close to unrelated here, so pacing on the former would have been wrong in a
   way that looked principled.
2. **The ramp is not monotone in quality.** KL at c = 2 (13.37) is *worse* than at c = 20
   (11.86). Intermediate temperatures compress large weights while amplifying small ones,
   which is worse than a clean binarization. Smooth in weight space does not mean smooth
   in behaviour.

## Why t, not c

Expanding the map for small t:

    F(x,t) = tanh(t x)/tanh(t) = x + (t^2/3)·x·(1 - x^2) + O(t^4)

so the perturbation grows like **t²**. But `t(c) = 1.3(e^0.22c - 1)` is nearly **linear**
for small c (t ≈ 0.286c), so a phase-linear ramp walks through the whole survivable band
at constant speed and leaves it almost immediately.

For scale: this checkpoint amplifies a single-ULP BF16 weight change (9.4e-7 relative)
into EAR 0.9967 (`reports/final_report.md`). At t = 0.15 the induced relative change in
the large weights is ~6% — about 64,000x larger. Death at t ≈ 0.15 is consistent with
the model's own measured sensitivity, not a surprise.

## The fix: geometric in temperature

`binary_qat.phase_from_progress_logt` ramps t geometrically,
`t = t_min·(t_max/t_min)^q`, with `t_min = 1e-3`:

| fraction of the run spent below t = 0.15 | |
|---|---:|
| phase-linear (`--ramp phase`) | 2.11% |
| geometric (`--ramp logt`) | **37.58%** |

An 18x reallocation of the token budget into the only region where the model is alive
enough to learn. `--ramp logt` is now the trainer default; `--ramp phase` is kept so the
original schedule stays runnable as an ablation.

## Caveat that limits all of the above

This is damage with **no training**. Training at each point is exactly what is supposed
to prevent it, and it demonstrably works at small scale: two mid layers taken to the hard
quantizer recovered from KL 1.596 to the FP baseline (0.269) in ~50 steps
(`reports/stage_b_binary_qat.md`). What the curve establishes is **where to spend the
training**, not whether training succeeds. Whether the model's adaptation can keep pace
with the ramp is what the pilot measures.

## Separately: the training corpus overlapped the evaluation splits

The frozen splits were drawn *from* `corpus_v5.jsonl`. Harmless for PTQ, where nothing
trains; not harmless for QAT — 18,120 `distribution_valid` / `distribution_test`
documents sat in the training stream, so the domains the corpus covers would have scored
partly on memorisation while `general`, which the corpus does not cover at all, would
not. `splits.jsonl` records every source document by byte offset, so the exclusion is
exact: `python -m slq_bridge.make_train_mask` →
`splits/train_exclude_idx.npy`, **216,888 / 235,008 docs trainable (92.29%)**, wired as
`--exclude-idx`. The trainer warns loudly when it is not supplied.

## The learning rate had to be measured too

The first pilot launch used peak lr 2e-4 — the value the ternary run used. That run
**froze the tied embedding**; binary QAT trains all 1.72B parameters including the
311M-parameter tied embedding/LM head, so the setting does not carry over. Measured, with
quantization inert at t <= 0.002:

| step | lr | KL | LM CE |
|---:|---:|---:|---:|
| 0 | 4e-7 | 0.0005 | 1.736 |
| 150 | 6e-5 | 0.323 | **0.676** (best) |
| 450 | 1.8e-4 | 0.691 | 1.032 |
| 1000 | 2e-4 | 0.805 | 1.131 |

Both losses went past their best and plateaued there, with the quantizer doing
essentially nothing — KL 0.805 is 8x worse than 4-bit GPTQ, produced entirely by the
optimizer. Aborted at step 1051 (`logs/binary_pilot_lr2e-4_aborted.log`).

`slq_bridge/run_lr_probe.sh` then swept lr at `--hold-phase 0`, where `t = 0` makes the
quantizer **exactly** the identity, so the student starts bit-exact and anything that
moves is the optimizer and loss blend alone. 300 steps per arm:

| lr | lm_w | KL @200 | LM @200 |
|---:|---:|---:|---:|
| **1e-5** | 0.5 | **0.131** | **0.486** |
| 3e-5 | 0.5 | 0.258 | 0.600 |
| 1e-4 | 0.5 | 0.544 | 0.880 |
| 3e-5 | 0.1 | 0.214 | 0.798 |

**Lower lr is monotonically better on both metrics at once** — there is no fit-vs-drift
trade-off being balanced here, the higher rates are simply destabilising. Dropping lm_w
0.5 -> 0.1 at fixed lr behaves as expected (KL 0.258 -> 0.214, LM 0.600 -> 0.798) and does
not change the picture, so the blend is kept.

Note the two regimes are qualitatively different: at 1e-5 the LM loss falls monotonically
(1.736 -> 0.517 -> 0.486) while KL plateaus near 0.13 — that is sharpening onto the
teacher's sampled outputs, which is what CE distillation is meant to do. At 2e-4 the LM
loss *reverses*, which is damage. Peak lr set to **1e-5**, decaying only to 5e-6 so the
hard-phase tail still has usable step size.

## Pilot configuration

20M tokens, ~5 h on GPUs 2+3 at the measured 1,100 tok/s (bs 4 x 384; bs 8 OOMs).

    --ramp logt --phases 20 --hard-frac 0.15 --progressive-tokens 20000000
    --split-layer 16 --bs 4 --max-train-len 384
    --lr 1e-5 --min-lr 5e-6 --warmup-steps 300 --sched-total 19000
    --exclude-idx .../train_exclude_idx.npy --snapshot-every 3000

Question it answers: does the loss recover as the ramp crawls through the cliff, and at
what tokens-per-recovery slope — the input needed to size the full run instead of
guessing it.

## Cost and expectation, for the record

Measured throughput 1,100 tok/s occupying **both** GPUs (all 1.72B params trainable with
FP32 latents, the quantizer rewrites every weight each step, and the pipeline split runs
the two halves in sequence). That is ~6x the GPU-hours per token of the earlier ternary
run (3,218 tok/s on one card).

| budget | wall time |
|---|---|
| 20M (pilot) | 5 h |
| 100M | ~1 day |
| 500M | 5.3 days |
| 1B | 10.5 days |

**Expectation anchor:** the shipped reference `prism-ml/Bonsai-1.7B-gguf` scores GSM8K
**66.3** against this project's BF16 baseline of **80.46**. A working 1.125 bpw model
costs ~14 points on GSM8K. Landing near 66 reproduces the reference; landing near 80 is
not a thing anyone has demonstrated at this bitwidth.
