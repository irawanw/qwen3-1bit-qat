# Stage C pilot — 20M-token progressive binarization

Run 2026-07-29, GPUs 2+3. 19,000 steps, **20,594,818 tokens**, 5.6 h at 1,022 tok/s.
Config: `--ramp logt --phases 20 --hard-frac 0.15 --lr 1e-5 --min-lr 5e-6 --bs 4
--max-train-len 384 --split-layer 16 --exclude-idx splits/train_exclude_idx.npy`.
Checkpoint `ckpt/binary_pilot.ckpt`, snapshots every 3,000 steps.
Log `logs/binary_pilot.log`. Metric rows `binary_pilot20M_c20`, `binary_pilot20M_m_c20`.

## Result

Measured on the frozen `distribution_valid` split (512 x 2048 tokens), same FP32-head
harness and gates as the entire PTQ ladder.

| model | bpw | EAR | KL | NLL ratio | top-1 |
|---|---:|---:|---:|---:|---:|
| 1-bit, untrained | 1.126 | 0.00254 | 11.857 | 7.746 | 0.0006 |
| **1-bit, 20M-token pilot** | **1.126** | **0.27181** | **4.344** | **3.207** | **0.3206** |
| *(ref)* W4 GPTQ act_order | 6.299 | 0.92511 | 0.095 | 1.025 | — |
| *(ref)* W8 GPTQ + emb8 | 8.188 | 0.99158 | 0.001 | 0.999 | — |

**The method works: EAR improved 107x and KL fell 2.7x versus cold conversion, at
identical 1.125 bpw in the exact deployment format.** Progressive binarization scales
from the two-layer Stage B demo to all 1.72B parameters including the tied embedding.

**The model is not yet usable.** Perplexity is 3.2x the teacher's and top-1 agreement is
32%. This is far from the reference `prism-ml/Bonsai-1.7B-gguf`, which loses only ~14
GSM8K points (66.3 vs this project's BF16 80.46) and must therefore sit at a far smaller
distribution gap.

## Task accuracy: non-functional

Exported to a plain BF16 Qwen3 directory (`slq_bridge/export_binary_hf.py`, verified at
`dist_to_hard 0.0000`, i.e. the true hard quantizer) and scored with the same harness as
the PTQ ladder. Seed 43, GSM8K 250 questions, ARC-C 300.

| benchmark | BF16 baseline | reference Bonsai-1.7B | **pilot 20M** | recovery |
|---|---:|---:|---:|---:|
| GSM8K | 0.8046 | 0.663 | **0.008** (2/250) | 1.0% |
| ARC-C | 0.7875 | — | **0.063** | 8.0% |

ARC-C is *below* the 25% random-guess floor because **76.7% of answers were unparseable** —
the model cannot reliably emit a choice letter. GSM8K truncated 23.6% of the time
(512 new tokens without concluding).

**This settles the KL -> accuracy question: KL 4.34 is a non-functional model.** No
ambiguity remains about whether the pilot's distribution numbers might still be usable.

### What the failure looks like

The model retained **form** and lost **content**:

> Q: *"Janet's ducks lay 16 eggs per day..."*
> A: *"### Step 1: Calculate the total number of **chickens** in the farmers' market..."*

> Q: *"A robe takes 2 bolts of blue fiber..."*
> A: *"1. Total number of **shirts**: 20  2. Number of **blueies**: 20  3. Number of
> **blueies**: 20 ..."* (repeating nine times)

Fluent English, correct markdown, LaTeX delimiters, the teacher's "Let's solve the problem
step by step" opener — all intact. The entities, the arithmetic and the reasoning are gone,
with frequent repetition loops.

That is coherent with the distribution metrics rather than a separate failure: formatting
tokens are high-frequency and cheap to match (hence 32% top-1), while content-bearing
tokens are rare and carry the KL. 20M tokens taught the model to *look* like the teacher,
not to reason like it.

### Harness bug found

`gsm8k_extract` raised `OverflowError: cannot convert float infinity to integer` on a
digit string long enough to overflow `float()`. The PTQ ladder never produced output
degenerate enough to trigger it. Fixed with a finiteness/magnitude guard and unit-tested;
any future evaluation of a badly damaged model would have hit the same wall.

`save_pretrained` also had to be bypassed — it routes through accelerate -> deepspeed,
which shells out to `nvcc`, absent in this environment. The exporter writes safetensors
directly. Stage D will need the same workaround.

## The run did not converge — training was still paying off when the budget ran out

Hard-phase KL, in order (47 logged points after the snap to true +-1):

| hard-phase progress | mean KL |
|---|---:|
| first ~500 steps | 0.945 |
| next ~500 | 0.829 |
| next ~500 | 0.761 |
| final ~850 | **0.712** |

A 25% improvement across the hard phase, still descending at the end. The snap itself
peaked at KL 1.306 and was absorbed within ~1,000 steps back to ~0.71 — the final
transition to the true quantizer is survivable and cheap. **20M tokens is well short of
the requirement; the budget for the real run should be set far higher.**

(Those are training-stream numbers, systematically lower than the held-out 4.34.)

## Corpus composition is confirmed as a real limitation

The decisive result. `general` is the only one of the five frozen eval domains with **zero
coverage in the training corpus** (it is wikitext via `cpt_text.jsonl`; the other four come
from `corpus_v5.jsonl`).

| domain | KL untrained | KL trained | damage repaired | EAR trained |
|---|---:|---:|---:|---:|
| tools | 13.469 | 2.962 | **78%** | 0.398 |
| code | 11.749 | 3.608 | **69%** | 0.318 |
| reasoning | 11.669 | 4.259 | **63%** | 0.301 |
| chat | 11.814 | 4.447 | **62%** | 0.243 |
| **general** | 10.584 | **6.430** | **39%** | **0.100** |

`general` began as the **least** damaged domain and finished as the **most** damaged. Same
model, same run, same quantizer — the only difference is corpus coverage. **Training
repairs only what it trains on.**

This turns the morning's composition concern from speculation into evidence. The corpus is
63.6M tokens, 49% code, with 0% general or academic prose, while the graded suite includes
ARC-C (science) and MMLU-Pro (academic breadth) — the two benchmarks with no coverage are
the ones most exposed.

Caveat on interpretation: NLL ratio does **not** rank the same way (general 2.76 is second
*best*, chat 4.36 worst), because wikitext is lower-entropy prose where absolute perplexity
is easier even when full-distribution match is poor. The recovery-fraction comparison above
is the controlled statement; the EAR/KL ranking alone would overstate it.

## Mechanism: the stated explanation was wrong

`slq_bridge/analyze_block_flattening.py` tested the claim in
`reports/stage_b_binary_qat.md` that training reshapes latent weights so within-block
magnitudes flatten and information migrates into the sign pattern. Across snapshots
3,000 → 15,000 (40 tensors):

| | step 3,000 | step 15,000 | change |
|---|---:|---:|---:|
| within-block magnitude CV | 0.7749 | 0.7748 | −0.0% |
| Q1_0 reconstruction error | 0.6101 | 0.6102 | +0.0% |
| within-block kurtosis | 4.144 | 4.144 | 0.0% |

**No flattening at all.** The checkpoints do differ (weights moved 2–4% relative), so this
is a real null result, not a loading bug. Binarization still destroys 61% of each weight
vector's norm at the end of training, exactly as at the start.

What did change:

| | step 3,000 | step 15,000 |
|---|---:|---:|
| `row_scale` spread (std) | 0.0077 | **0.0166** (2.1x) |
| `in_scale` spread (std) | 0.00045 | **0.00202** (4.5x) |

So the model does **not** make the rounding error smaller — it makes the error *harmless*,
arranging it to cancel across the ~2,048-term sums that form each output, and leaning
heavily on the learnable scales, which started uniform at 1.0 and fanned out.

Consequence for Stage D: **the learnable scales are load-bearing.** The exporter must fold
`row_scale` into the FP16 group scales and `in_scale` into its producer exactly, and verify
it numerically — this is no longer a formality.

Scope: 40 weight tensors from early layers. Values were identical to four decimals across
all five snapshots, so other layers are unlikely to differ, but 198 were not all checked.

## What this says about the full run

1. **Fix the corpus first.** A multi-day run on a corpus that demonstrably fails to protect
   uncovered domains is the expensive version of this mistake. Teacher generation runs at
   ~700 tok/s per GPU (measured), ~9 h on two GPUs to double the corpus. ARC-C has a local
   train split (1,119) usable the way GSM8K train already is; MMLU-Pro has **no** train
   split (test 12,032 / validation 70), so its coverage must be synthesised by topic and
   never drawn from the benchmark.
2. **Budget far above 20M tokens.** The hard-phase curve had not flattened.
3. **Consider more hard-phase time specifically.** `--hard-frac 0.15` gave ~3,000 steps and
   the gains there were still large and steady; the ramp itself is comfortably paced.
4. A GSM8K run on this pilot checkpoint would calibrate the KL → task-accuracy mapping,
   which is currently a guess. Cheap relative to the decisions it informs.
