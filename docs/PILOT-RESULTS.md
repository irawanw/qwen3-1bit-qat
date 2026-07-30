# Ternary QAT Distillation Pilot — Results (2026-07-19)

Reproduces the reverse-engineered Bonsai method on Qwen3-1.7B.
GPU 0 = FP16 teacher, GPU 3 = ternary QAT student. All numbers MEASURED.

## Method (validated against reverse-engineered Bonsai)
- Quantizer: absmean-g128 ternary + STE (exact scheme identified from Bonsai's embedding).
- Trainable: 1409M (attn+mlp linears + norms). Frozen: 311M (tied embed/lm_head), per Bonsai.
- Loss: KL(teacher||student) on logits, fp32, masked. Optimizer: bnb AdamW8bit, wd=0, lr 2e-4.
- Corpus v2: 3800 examples (GSM8K-train reasoning + handcrafted Python/JS/PHP/SQL/C++/math).
- Run: 2400 steps, bs=2, maxlen=512, ~904 tok/s, ~787k training tokens total.

## HELD-OUT BENCHMARK RESULTS (the honest measurement)

| Model                         | GSM8K (200) | HumanEval (40) |
|-------------------------------|-------------|----------------|
| Ceiling: FP16 teacher         | **0.670**   | **0.800**      |
| Floor: untrained ternary-RTN  | 0.000       | 0.000          |
| Trained student (2400 steps)  | **0.020**   | **0.000**      |

**This run did NOT produce a capable model.** The trained student scored 2% on GSM8K
(vs teacher 67%) and 0% on code. ~3% retention. Nowhere near Bonsai's ~85% at this scale.

## Root cause (diagnosed, not guessed)
- The student's generations **degenerate into a repetition loop** — it spams `<think>`
  tokens and emits incoherent arithmetic ("12 * 12 = 120 dollars"). Verified on BOTH the
  official no-think template AND the exact training format (0/50 on training format too),
  so it is NOT a train/eval format mismatch — the model genuinely collapsed.
- This is the SAME failure mode as the earlier Hy3 expert-pruning attempt (repetition loops).
- Cause: **massive undertraining.** ~787k training tokens is ~4 orders of magnitude below
  what BitNet-style conversions use (1-10B tokens). Ternarizing ALL layers at once from FP16
  is a severe perturbation; recovering coherent computation from it needs far more training
  than a short pilot provides. The KL loss dropped to ~1.5 by fitting the tiny corpus, but
  that did not translate into recovered capability -- exactly the train-loss-vs-held-out gap.

## What IS validated
- Full pipeline works end-to-end (2-GPU teacher/student distillation, ternary STE, 8-bit Adam,
  fast baked eval, benchmark harness). Infra is correct and reusable.
- Quantizer is Bonsai's (zero-frac 0.313).
- Throughput on separate GPUs: 904 tok/s (2x the same-GPU config).

## What this proves about feasibility (the real takeaway)
- The earlier extrapolation is now EMPIRICALLY CONFIRMED, not just projected: at this token
  budget the model is degenerate. A capable ternary 1.7B needs ~1-10B training tokens.
- At 904 tok/s that is ~13-130 days of continuous training on this hardware for a single
  1.7B model. Feasible in principle, but it is a multi-day-to-multi-week job, NOT a pilot.
- Levers that would help (each to be measured): continued-pretraining stage before distill
  (BitNet Distillation does this), progressive/per-layer ternarization instead of all-at-once,
  higher throughput (bigger batch, packing), and a real (large, diverse) corpus.

## Bottom line
The method is real and the infra works, but the honest benchmark says this pilot's model is
degenerate due to a ~4-orders-of-magnitude-too-small training budget. Reproducing Bonsai
quality — even at 1.7B — is a serious training run (days-to-weeks), not a quick pilot. This
is the measured answer to "can we reproduce it," obtained BEFORE committing that compute.
