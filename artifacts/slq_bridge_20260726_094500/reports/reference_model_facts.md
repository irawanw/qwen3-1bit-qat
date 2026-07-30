# What the reference model actually is — from the whitepaper, not inference

Read 2026-07-31 from `1-bit-bonsai-8b-whitepaper.pdf` (PrismML, March 31 2026), which had
been sitting unread in a job temp directory for the whole project. It settles three things
that earlier notes got wrong or left open.

## 1. The format is confirmed — end-to-end 1-bit

> *"a true end-to-end 1-bit weight language model ... with 1-bit precision applied across
> embeddings, attention layers, MLP layers, and the LM head"*

Format `Q1_0_g128`: 1-bit bitpacked weights with FP16 group-wise scaling. The family
includes *"smaller sister models 1-bit Bonsai 1.7B and 4B"*. So the target this project has
been building toward — binary everything, including the tied embedding — is correct.

## 2. There are TWO Bonsai families, and earlier work reverse-engineered the other one

`docs/PILOT-RESULTS.md` (2026-07-19) concluded Bonsai was **ternary** absmean-g128 with a
**frozen** tied embedding, identified from measured weights (`zero-frac 0.313` — binary has
no zeros). That analysis was correct **for the model it examined**: prism-ml also ships
`Ternary-Bonsai-1.7B`, an earlier and different product.

The 1-bit family is a separate, later release. Both exist; the notes describe different
models. This is why the local HF cache entry is named `Ternary-Bonsai-1.7B-unpacked` while
the target here is the 1-bit one.

## 3. The bar is NOT near-lossless — it is ~75% retention

Whitepaper Table 6 (average over MMLU-Redux, MuSR, GSM8K, HumanEval+, IFEval, BFCLv3):

| model | size | average score |
|---|---:|---:|
| Qwen3 1.7B (FP16) | 3.44 GB | **66.57** |
| **1-bit Bonsai 1.7B** | **0.24 GB** | **49.60** |

**49.60 / 66.57 = 74.5% retention.** The reference gives up a quarter of the model's
average benchmark capability in exchange for 14x compression. Its selling point is
explicitly *intelligence per gigabyte*, not parity.

Per-benchmark, from Table 9:

| MMLU-Redux | GPQA-D | MuSR | IFEval | IFBench | GSM8K | MATH-500 | HumanEval+ | MBPP+ | BFCLv3 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 43.2 | 20.7 | 45.1 | 63.0 | 13.8 | **66.3** | 34.4 | 45.1 | 42.3 | 34.9 |

The "GSM8K 66.3" figure used throughout this project is confirmed correct — but it is the
model's *strongest* result, not typical. Quoting it alone overstates the reference by a
wide margin, and earlier reports in this repo did exactly that.

## 4. The training method is NOT disclosed

> *"PrismML's differentiation begins with the method that makes 1-bit language models
> practical. This foundation comes from **proprietary Caltech intellectual property**."*

That is the entire methodological disclosure. No recipe, no token budget, no data
description, no ablations. The document is a deployment whitepaper — footprint, throughput,
energy, benchmarks.

**Consequence:** this project's `binary_qat.py` is a reconstruction from public research
(BinaryLLM, arXiv:2508.06974), not a reproduction of PrismML's method. It may be the same
idea or substantially weaker, and no available evidence distinguishes those. Any claim that
we are "reproducing Bonsai" should be stated as "reaching Bonsai's published numbers by an
independent route".

## What this changes

- **The success criterion.** ~75% average retention at 0.24 GB, not near-lossless. This is
  materially easier than what earlier framing implied.
- **What a negative result means.** If our recipe plateaus below the bar, that is evidence
  about *our* reconstruction, not about 1-bit feasibility — the reference proves the format
  can hold a usable model.
- **Why the scaling study is the right experiment.** Since the method is undisclosed, the
  useful contribution is not matching their number but establishing whether *this* recipe
  improves predictably with compute, so it can be extrapolated to more hardware or a larger
  backbone.
