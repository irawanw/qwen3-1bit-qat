"""python -m slq_bridge.make_splits -- build the four frozen, deduplicated splits.

  gptq_calib         512 seq   GPTQ Hessian/calibration
  allocation_calib   512 seq   sensitivity estimation
  distribution_valid 512 seq   selection / hyperparameters
  distribution_test 2048 seq   final DL claim, never tuned against

Sequences are 2048 tokens, packed from same-domain documents (the source corpora
top out around 520 tokens per document, so packing is the only way to reach the
recipe's preferred 2048-token calibration length). Cross-document attention
inside a packed sequence is identical for teacher and candidate, so it cannot
bias a teacher-vs-candidate comparison.

Domains: general (wikitext-103), code, reasoning, chat, tools.

Every member document is hashed with SHA-256 over NFKC/whitespace/case-normalized
text. Members are deduplicated across all four splits and rejected if they exactly
match, or share any 13-gram with, GSM8K-test or HumanEval(+) prompts.
"""
import argparse
import hashlib
import json
import os
import random

import numpy as np

from . import common

SEQ_LEN = 2048
DOMAINS = ("general", "code", "reasoning", "chat", "tools")
SPLIT_SIZES = {"gptq_calib": 512, "allocation_calib": 512,
               "distribution_valid": 512, "distribution_test": 2048}
NGRAM = 13


# ------------------------------------------------------------------ contamination

def ngrams(text, n=NGRAM):
    # blake2b-64 rather than Python's salted str hash, so the contamination
    # decision is reproducible across processes.
    w = common.normalize_text(text).split()
    return {hashlib.blake2b(" ".join(w[i:i + n]).encode(), digest_size=8).digest()
            for i in range(max(0, len(w) - n + 1))}


def load_benchmark_guard(bench_dir):
    """Exact hashes + 13-gram set for every benchmark question we may score on."""
    exact, grams, sources = set(), set(), {}
    def add(text, src):
        exact.add(common.text_hash(text))
        grams.update(ngrams(text))
        sources[src] = sources.get(src, 0) + 1

    p = os.path.join(bench_dir, "gsm8k_test.jsonl")
    if os.path.exists(p):
        for l in open(p):
            add(json.loads(l)["question"], "gsm8k_test")
    p = os.path.join(bench_dir, "humaneval.jsonl")
    if os.path.exists(p):
        for l in open(p):
            d = json.loads(l)
            add(d.get("prompt", ""), "humaneval")
    p = os.path.expanduser("~/.cache/evalplus/HumanEvalPlus-v0.1.10.jsonl")
    if os.path.exists(p):
        for l in open(p):
            add(json.loads(l).get("prompt", ""), "humaneval_plus")
    return {"exact": exact, "grams": grams, "sources": sources}


def guard_selftest(guard, bench_dir):
    """Positive control: the guard must flag verbatim and lightly-edited benchmark text.

    A silently broken contamination filter is worse than none, so this runs before
    every split build and its result is recorded in the report.
    """
    checks = []
    p = os.path.join(bench_dir, "gsm8k_test.jsonl")
    q = json.loads(open(p).readline())["question"]
    checks.append(("gsm8k_test_verbatim", contaminated(q, guard), True))
    checks.append(("gsm8k_test_recased_padded",
                   contaminated("Question:  " + q.upper() + "  Answer:", guard), True))
    checks.append(("gsm8k_test_embedded_in_chat",
                   contaminated("Sure! " + q + " Let me solve this step by step.", guard), True))
    he = json.loads(open(os.path.join(bench_dir, "humaneval.jsonl")).readline())["prompt"]
    checks.append(("humaneval_verbatim", contaminated(he, guard), True))
    checks.append(("clean_negative_control",
                   contaminated("The mitochondrion is the powerhouse of the cell, and it "
                                "generates most of the chemical energy needed to power "
                                "biochemical reactions inside a living cell.", guard), False))
    results = [{"case": name, "flagged_as": reason, "expected_flag": exp,
                "pass": bool(reason) == exp} for name, reason, exp in checks]
    failed = [r for r in results if not r["pass"]]
    if failed:
        raise SystemExit(f"contamination guard self-test FAILED: {failed}")
    return results


def contaminated(text, guard):
    if common.text_hash(text) in guard["exact"]:
        return "exact_match"
    if guard["grams"] & ngrams(text):
        return f"{NGRAM}gram_overlap"
    return None


# ------------------------------------------------------------------ document index

def first_user_turn(text):
    tag = "<|im_start|>user\n"
    if tag not in text:
        return None
    return text.split(tag, 1)[1].split("<|im_end|>", 1)[0]


def index_documents(corpus, prompts, cpt, seed):
    """One streaming pass: (domain, byte offset) for every candidate document."""
    cat_of = {}
    with open(prompts) as f:
        for line in f:
            d = json.loads(line)
            cat_of[common.text_hash(d["q"])] = d["cat"]

    docs = {d: [] for d in DOMAINS}
    cat_to_domain = {"code": "code", "reasoning": "reasoning", "chat": "chat", "tools": "tools"}
    with open(corpus, "rb") as f:
        off = 0
        for line in f:
            n = len(line)
            try:
                q = first_user_turn(json.loads(line)["text"])
            except Exception:
                q = None
            if q:
                cat = cat_of.get(common.text_hash(q))
                dom = cat_to_domain.get(cat)
                if dom:
                    docs[dom].append((corpus, off, n))
            off += n

    with open(cpt, "rb") as f:
        off = 0
        for line in f:
            docs["general"].append((cpt, off, len(line)))
            off += len(line)

    rng = random.Random(seed)
    for d in DOMAINS:
        rng.shuffle(docs[d])
    return docs


def read_doc(path, off, n):
    with open(path, "rb") as f:
        f.seek(off)
        return json.loads(f.read(n))["text"]


# ------------------------------------------------------------------ packing

def pack_domain(domain, doc_refs, need_seqs, tok, guard, stats):
    """Greedily pack deduplicated, uncontaminated documents into 2048-token rows."""
    seqs, cur_ids, cur_members = [], [], []
    for path, off, n in doc_refs:
        if len(seqs) >= need_seqs:
            break
        text = read_doc(path, off, n)
        h = common.text_hash(text)
        if h in stats["seen"]:
            stats["dup"] += 1
            continue
        reason = contaminated(text, guard)
        if reason:
            stats["contaminated"][reason] = stats["contaminated"].get(reason, 0) + 1
            stats["contaminated_examples"].setdefault(reason, []).append(text[:200])
            continue
        stats["seen"].add(h)
        ids = tok(text, add_special_tokens=False).input_ids
        if len(ids) < 32:
            stats["too_short"] += 1
            continue
        cur_ids.extend(ids)
        cur_members.append({"hash": h[:16], "source": os.path.basename(path),
                            "offset": off, "n_tokens": len(ids)})
        while len(cur_ids) >= SEQ_LEN and len(seqs) < need_seqs:
            seqs.append({"domain": domain, "tokens": cur_ids[:SEQ_LEN],
                         "members": cur_members, "n_members": len(cur_members)})
            cur_ids = cur_ids[SEQ_LEN:]
            cur_members = []
    return seqs


def quota(total, k):
    """Split `total` sequences as evenly as possible across k domains."""
    base, rem = divmod(total, k)
    return [base + (1 if i < rem else 0) for i in range(k)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=common.BASE_MODEL)
    ap.add_argument("--corpus", default=os.path.join(common.PROJECT, "corpus_v5.jsonl"))
    ap.add_argument("--prompts", default=os.path.join(common.PROJECT, "prompts_v5.jsonl"))
    ap.add_argument("--cpt", default=os.path.join(common.PROJECT, "bench", "cpt_text.jsonl"))
    ap.add_argument("--bench", default=os.path.join(common.PROJECT, "bench"))
    ap.add_argument("--out", default=None)
    ap.add_argument("--seed", type=int, default=20260726)
    a = ap.parse_args()

    run = common.init_run_dir(a.out) if a.out else common.resolve_run()
    common.event(run, "splits", "start", seed=a.seed, seq_len=SEQ_LEN)

    tok = common.load_tokenizer(a.model)
    guard = load_benchmark_guard(a.bench)
    selftest = guard_selftest(guard, a.bench)
    common.event(run, "splits", "benchmark guard built + self-test passed",
                 exact=len(guard["exact"]), grams=len(guard["grams"]),
                 sources=guard["sources"], selftest_cases=len(selftest))

    docs = index_documents(a.corpus, a.prompts, a.cpt, a.seed)
    common.event(run, "splits", "documents indexed",
                 **{d: len(docs[d]) for d in DOMAINS})

    # Per-split domain quotas first; the per-domain total is their sum, so
    # rounding can never leave the last split short.
    split_order = ("gptq_calib", "allocation_calib", "distribution_valid", "distribution_test")
    split_quota = {s: dict(zip(DOMAINS, quota(SPLIT_SIZES[s], len(DOMAINS)))) for s in split_order}
    total_per_domain = [sum(split_quota[s][d] for s in split_order) for d in DOMAINS]

    stats = {"seen": set(), "dup": 0, "too_short": 0,
             "contaminated": {}, "contaminated_examples": {}}
    per_domain = {}
    for dom, need in zip(DOMAINS, total_per_domain):
        per_domain[dom] = pack_domain(dom, docs[dom], need, tok, guard, stats)
        common.event(run, "splits", "packed", domain=dom,
                     sequences=len(per_domain[dom]), needed=need)
        if len(per_domain[dom]) < need:
            raise SystemExit(f"domain {dom}: only {len(per_domain[dom])}/{need} sequences available")

    # Interleave domains, then hand out split-by-split so every split is stratified.
    rng = random.Random(a.seed + 1)
    assigned = {s: [] for s in SPLIT_SIZES}
    cursors = {d: 0 for d in DOMAINS}
    for split in split_order:
        for dom in DOMAINS:
            k = split_quota[split][dom]
            chunk = per_domain[dom][cursors[dom]:cursors[dom] + k]
            assert len(chunk) == k, f"{split}/{dom}: {len(chunk)} < {k}"
            assigned[split].extend(chunk)
            cursors[dom] += k
        rng.shuffle(assigned[split])

    splits_dir = os.path.join(run, "splits")
    os.makedirs(splits_dir, exist_ok=True)
    jsonl = os.path.join(run, "splits.jsonl")
    open(jsonl, "w").close()
    manifest_splits = {}
    for split, rows in assigned.items():
        arr = np.array([r["tokens"] for r in rows], dtype=np.int32)
        npy = os.path.join(splits_dir, f"{split}.npy")
        np.save(npy, arr)
        for i, r in enumerate(rows):
            common.append_jsonl(jsonl, {
                "split": split, "seq_id": i, "domain": r["domain"],
                "n_tokens": SEQ_LEN, "n_members": r["n_members"],
                "members": r["members"], "seed": a.seed,
            })
        manifest_splits[split] = {
            "n_sequences": len(rows), "seq_len": SEQ_LEN,
            "tokens_npy": os.path.relpath(npy, run),
            "sha256": common.sha256_file(npy),
            "by_domain": {d: sum(1 for r in rows if r["domain"] == d) for d in DOMAINS},
        }
        common.event(run, "splits", "wrote split", split=split, n=len(rows),
                     by_domain=manifest_splits[split]["by_domain"])

    report = {
        "seed": a.seed, "seq_len": SEQ_LEN, "domains": list(DOMAINS),
        "splits": manifest_splits,
        "unique_documents_used": len(stats["seen"]),
        "rejected_duplicates": stats["dup"],
        "rejected_too_short": stats["too_short"],
        "rejected_contaminated": stats["contaminated"],
        "contamination_examples": {k: v[:3] for k, v in stats["contaminated_examples"].items()},
        "benchmark_guard": {"n_exact": len(guard["exact"]), "n_grams": len(guard["grams"]),
                            "sources": guard["sources"], "ngram": NGRAM,
                            "selftest": selftest},
        "sources": {"corpus": a.corpus, "prompts": a.prompts, "cpt": a.cpt},
        "notes": [
            "packed sequences concatenate same-domain documents to reach 2048 tokens",
            "corpus_v5/prompts_v5 are teacher-generated self-distillation data; "
            "general domain is wikitext-103 via bench/cpt_text.jsonl",
        ],
    }
    with open(os.path.join(run, "reports", "splits_report.json"), "w") as f:
        json.dump(report, f, indent=2, sort_keys=True)
    common.event(run, "splits", "done", unique_docs=len(stats["seen"]),
                 contaminated=sum(stats["contaminated"].values()), dup=stats["dup"])
    print(json.dumps({k: report[k] for k in (
        "unique_documents_used", "rejected_duplicates", "rejected_contaminated",
        "rejected_too_short")}, indent=2))
    print(f"run: {run}")


if __name__ == "__main__":
    main()
