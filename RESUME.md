# Resume here — updated 2026-07-29 (PTQ phase CLOSED; Stage B DONE)

Run directory: `artifacts/slq_bridge_20260726_094500`
Plan of record: `FINAL-PLAN.md` (wires `CLAUDE_OPUS_EXECUTION_PROMPT.md` to the 1-bit goal)

## Where we are right now

The 1-bit line has started. **Stage B is complete and all its gates pass** —
`binary_qat.py`, `test_binary_qat.py`, and `--quant binary` in
`full_train_progressive.py`. Full write-up: `reports/stage_b_binary_qat.md`.

Headline gates: phase 0 reproduces the BF16 model with **max |Δlogit| = 0.000e+00**;
bpp accounting is **1.125 quantized / 1.126071 whole-model / 242.2 MB**; two 1-bit mid
layers at the hard quantizer recover from KL 1.596 to the FP baseline (0.269) in ~50–100
steps. Runs at 11.2 GB peak split across GPUs 2 and 3 (one 24 GB card is ~1.5 GB short).

### Stage C findings so far (2026-07-29, before any successful long run)

1. **The training corpus overlapped the eval splits.** The frozen splits were drawn FROM
   `corpus_v5.jsonl`; harmless for PTQ, not for QAT. Fixed exactly (byte offsets are in
   `splits.jsonl`): `python -m slq_bridge.make_train_mask` writes
   `splits/train_exclude_idx.npy`, 216,888/235,008 docs trainable (92.29%), passed as
   `--exclude-idx`. The trainer warns loudly if it is missing. **Always pass it.**
2. **The default phase pacing was wrong.** Untrained damage is a cliff at t~0.15
   (c<0.5), and phases 0.75..20 are all the same dead model. `--ramp logt` (now the
   default) is geometric in temperature and puts 37.6% of the run below t=0.15 instead
   of 2.1%. Full derivation and tables: `reports/stage_c_pacing.md`.
3. **lr 2e-4 (inherited from the ternary run) destroys this model.** The ternary run
   froze the tied embedding; this one trains all 1.72B params including the 311M-param
   tied embedding/LM head. Measured, with quantization inert at t<=0.002:
   step 0 kl 0.0005 / lm 1.736 -> step 150 kl 0.323 / lm 0.676 -> step 1000 kl 0.805 /
   lm 1.131 (both losses past their best, flat). Aborted at step 1051;
   log kept at `logs/binary_pilot_lr2e-4_aborted.log`.
   An lr probe at `--hold-phase 0` (quantizer exactly identity, so the optimizer is
   isolated) is the way to pick the replacement: `slq_bridge/run_lr_probe.sh`.
4. **Measured throughput: 1,100 tok/s** on GPUs 2+3 (bs 4 x 384; bs 8 OOMs) = ~6x the
   GPU-hours per token of the ternary run. 20M tok = 5 h, 500M = 5.3 days.
5. **Expectation anchor:** the reference `prism-ml/Bonsai-1.7B-gguf` scores GSM8K 66.3
   vs this project's BF16 80.46. A working 1.125 bpw model costs ~14 GSM8K points.

New tooling this session: `slq_bridge/eval_binary.py` (frozen 5-domain harness against a
live QAT model; phase 0 verified at EAR 1.000000 / KL 0.0), `make_train_mask.py`,
`run_binary_damage_curve.sh`, `run_binary_cliff.sh`, `run_lr_probe.sh`.

**Next: Stage C** — the 20-phase progressive run. Command shape:

```
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CUDA_VISIBLE_DEVICES=2,3 \
python3 full_train_progressive.py --quant binary --cache teacher_cache_v6_npy \
  --split-layer 16 --dev cuda:0 --dev2 cuda:1 --ramp logt \
  --exclude-idx artifacts/slq_bridge_20260726_094500/splits/train_exclude_idx.npy \
  --lr <FROM THE PROBE, NOT 2e-4> --bs 4 --max-train-len 384 \
  --progressive-tokens <budget> --ckpt <new ckpt> --resume
```

Still to decide: peak lr (probe in flight), token budget (the pilot's recovery slope is
what sizes it), teacher mode, and corpus composition — the corpus is 49% code with 0%
general/academic prose, while the graded suite includes ARC-C and MMLU-Pro. ARC-C has a
local train split (1,119) usable like GSM8K train; MMLU-Pro has NO train split (test
12,032 / validation 70), so its coverage must be synthesised by topic, never drawn from
the benchmark. Teacher generation runs at ~700 tok/s per GPU (measured), ~9 h on two GPUs
to double the corpus.

---

## Headline

Post-training quantization is **finished**. It cannot approach 1 bit on this checkpoint.
The verified best PTQ model is **8.19 bpp / 1.76 GB, bridge-pass** (DL + TL).
**Everything below ~8 bits fails.** Therefore the 1-bit target requires *training*, which
is the next stage.

---

## Execution-prompt milestones

| # | milestone | status |
|---|---|---|
| 1 | metric identity tests | DONE — `reports/phase_0_summary.md` |
| 2 | BF16 baseline frozen | DONE — GSM8K .8046 / ARC-C .7875 / HumanEval+ .6789 / MMLU-Pro .3270 |
| 3 | uniform GPTQ ladder W8/W6/W5/W4 | DONE (plus W7, W3, W2 and act_order/damping grids) |
| 4 | mixed bit allocation | **DONE** — mixed did not beat uniform |
| 5 | task eval only for DL-passers | DONE — W8 and W8+emb8 both bridge-pass |
| 6 | final report | **DONE** — `reports/final_report.md` |

## Verified results

Uniform ladder (asym GPTQ, g128, act_order, damp 0.01, 512x2048 calibration):

| candidate | quantized bpp | whole bpp | EAR | KL | NLL ratio | verdict |
|---|---:|---:|---:|---:|---:|---|
| W8 + act_order | 8.19 | 9.60 | 0.9919 | 1.23e-3 | 0.9996 | **bridge-pass** |
| **W8 + act_order + 8-bit tied head** | **8.19** | **8.19** | 0.9916 | 1.29e-3 | 0.9991 | **bridge-pass, 1.76 GB, 99.99% coverage** |
| W7 + act_order | 7.18 | 8.78 | 0.9881 | 2.54e-3 | 1.0020 | near-lossless |
| W6 + act_order | 6.17 | 7.95 | 0.9798 | 7.18e-3 | 1.0109 | near-lossless |
| W5 (no act_order) | 5.16 | 7.12 | 0.9422 | 5.85e-2 | 1.0330 | lossy |
| W4 (no act_order) | 4.16 | 6.30 | 0.8881 | 2.39e-1 | 1.1178 | lossy |

TL gates (paired per-example bootstrap, 10k resamples):
- `w8_g128_asym_actorder`: mean recovery 0.99945, worst 0.9928, CI lower -0.705 pp -> TL-pass
- `w8_..._emb8`: mean recovery 0.99549, worst 0.9806, CI lower -0.657 pp -> TL-pass

Mixed allocation (rectified marginals, 32 permutations):

| budget | quantized bpp | EAR | KL | verdict |
|---:|---:|---:|---:|---|
| 6.0 | 6.00 | 0.9733 | 0.0118 | near-lossless |
| 5.5 | 5.50 | 0.9661 | 0.0192 | fail 1 |
| 5.0 | 5.00 | 0.9550 | 0.0350 | fail 2 -> descent stopped per recipe |

**Mixed did not beat uniform**: at ~6 bits, uniform W6 gets KL 0.0072 vs mixed 0.0118.

## Phase 3 findings worth keeping

1. **Raw Shapley marginals are unusable directly.** ~8% came out negative (physically
   impossible). The ILP harvested exactly those: at budget 6.0 it put 8 groups at 2 bits
   for a predicted KL of **-0.114**; measured was **+0.126**, i.e. *worse than uniform W5
   while using 0.84 more bits per weight*. Fixed by clamping at zero plus an isotonic
   (monotone-in-bitwidth) projection -> KL 0.126 -> 0.0118 at identical budget, 10.6x.
2. **Shapley underestimates combined damage.** Predicted vs measured: 0.0035 vs 0.0118 at
   budget 6.0 (3.4x), 0.0078 vs 0.0192 at 5.5 (2.5x). Errors compound across groups rather
   than adding. The recipe's >20% calibration rule caught it every time.
3. **Convergence needed 32 permutations.** 8-vs-16 was unstable (80.4% allocation
   agreement, quartile Spearman 0.877). 16-vs-32 is stable (91.1%, 0.928).
4. **Sensitivity structure**: at 4 bits `attn_qkv` is ~20x more sensitive than `attn_o`
   (reproduces SLQ's K/V finding). At 2 bits the ordering *inverts* — `mlp_gate_up`
   dominates. Mid layers are more sensitive than early/late, which **contradicts** SLQ's
   report on larger models. This ranking is the curriculum-ordering input for the 1-bit run.

---

## Completed overnight (was in flight at the pause)

Both finished; GPUs 2 and 3 are free.

**Mixed vs uniform at matched bits-per-weight (act_order on both sides):**

| candidate | quantized bpp | mixed KL | uniform KL | winner |
|---|---:|---:|---:|---|
| single-pass sequential mixed | 5.998 | 0.0105 | 0.0089 | uniform |
| assembled mixed | 5.998 | 0.0118 | 0.0089 | uniform |
| mixed @5.5 | 5.500 | 0.0192 | 0.0167 | uniform |
| mixed @5.0 | 4.999 | 0.0350 | 0.0315 | uniform |

Single-pass sequential quantization is **11.5% better** than assembling tensors from
separate uniform runs, confirming the compensation-mismatch theory -- but it does **not**
flip the verdict. Uniform wins at every matched budget.

Fair uniform baselines added: `w5_g128_asym_actorder` (KL 0.0254) and
`w4_g128_asym_actorder` (KL 0.0952), so the comparison below 6 bits is no longer
confounded. act_order is worth 2.3-2.5x in KL down there.

## Next, in order

1. ~~Collect in-flight results~~ DONE. ~~Milestone 6 final report~~ DONE.
   **The PTQ phase is closed. Do not re-open it.**
2. ~~Stage B: `binary_qat.py`~~ **DONE** — `reports/stage_b_binary_qat.md`.
3. **Stage C: the 20-phase progressive run.** Pace the phases (front-loaded — over half
   the weight-space distortion happens in the first quarter of the ramp), keep the last
   `--hard-frac` of the budget at the deployment quantizer, and log
   `slq_bridge/eval_distribution.py` metrics every phase as the recipe requires.
4. Stage D: GGUF `Q1_0_g128` export + llama.cpp verification. `binary_payload()` already
   emits the exact block content (int8 signs + FP16 group scales); the exporter must also
   fold each `in_scale` into its producer per the table in `reports/stage_b_binary_qat.md`.
5. Stage E: final evaluation vs the BF16 baseline and the reference model.

## Decisions still open

- **Teacher mode**: online BF16 teacher (18.2 + 3.4 = 21.6 GB, fits 24 GB, removes the
  66M-token data ceiling) vs the existing 39 GB cached top-50 logits (576-token, 235k seqs).
- **Data**: `corpus_v5.jsonl` is only ~66M tokens; a 1B-token run is 16 epochs. Larger
  corpus download probably needed.
- **IFEval**: needs `langdetect`, `immutabledict`, `nltk` installed to join the TL suite.
  Currently excluded and logged as a blocker.
- **GPUs**: 2 and 3 approved by the user (overrides the prompt's "GPU 2 only"). GPU 1 is
  running an unrelated job. Binary QAT **requires both** — FP32 latents for all 1.72B
  params plus grads plus AdamW8bit state is 17.2 GB before activations, and one 24 GB
  card OOMs. `--split-layer 16` runs at 11.2 GB peak.
- **Phase pacing**: undecided. `dist_to_hard` by phase: c0 0.752, c5 0.302, c10 0.153,
  c15 0.085, c19 0.054, c20 0.000. A uniform token budget per phase would spend most of
  the run on phases that barely move the weights.
- **Scale-init ablation**: `scale_init_mode()` is implemented but off. Turning it on
  costs exact phase-0 identity, so it has to be measured rather than assumed.

## Environment

Disk 178 GB free (reclaimed 121 GB: 10 abandoned checkpoints + duplicate `.npz` cache).
