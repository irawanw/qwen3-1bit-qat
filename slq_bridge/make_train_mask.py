"""python -m slq_bridge.make_train_mask -- build the QAT training exclusion list.

The frozen evaluation splits were drawn FROM corpus_v5.jsonl (and cpt_text.jsonl). That
was harmless for post-training quantization, where nothing is trained. It is not
harmless for QAT: training on corpus_v5 unfiltered puts distribution_valid /
distribution_test sequences into the training stream, so the eval domains that the
corpus covers would score partly on memorisation while `general` -- which the corpus
does not cover at all -- would not. That is exactly the comparison Stage C needs to make,
so the confound has to go.

splits.jsonl records every source document by byte offset, so the exclusion is exact
rather than heuristic. Emits:

    <run>/splits/train_exclude_idx.npy    corpus_v5 LINE indices to skip
    <run>/reports/train_mask.json         counts, per split and per domain

The teacher cache (teacher_cache_v6_npy) is in corpus order, so line index == cache row
index; the trainer just samples from the complement. No cache regeneration needed.
"""
import argparse
import json
import os
from collections import defaultdict

import numpy as np

from . import common

CORPUS = "/home/green-gpu/bonsai-pilot/corpus_v5.jsonl"


def offset_to_line(path):
    """byte offset -> line index, as splits.jsonl stores offsets."""
    m, off, i = {}, 0, 0
    with open(path, "rb") as f:
        for line in f:
            m[off] = i
            off += len(line)
            i += 1
    return m, i


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default=None)
    ap.add_argument("--corpus", default=CORPUS)
    ap.add_argument("--splits", nargs="*", default=["distribution_valid", "distribution_test"],
                    help="splits whose source documents must never be trained on")
    ap.add_argument("--also-calib", action="store_true",
                    help="additionally exclude gptq_calib / allocation_calib sources")
    a = ap.parse_args()

    run = common.resolve_run(a.run)
    want = set(a.splits)
    if a.also_calib:
        want |= {"gptq_calib", "allocation_calib"}

    per_split = defaultdict(set)
    per_domain = defaultdict(set)
    with open(os.path.join(run, "splits.jsonl")) as f:
        for line in f:
            r = json.loads(line)
            if r["split"] not in want:
                continue
            for m in r["members"]:
                if m["source"].endswith("corpus_v5.jsonl"):
                    per_split[r["split"]].add(m["offset"])
                    per_domain[r["domain"]].add(m["offset"])

    off2line, n_lines = offset_to_line(a.corpus)
    excl_off = set().union(*per_split.values()) if per_split else set()
    missing = [o for o in excl_off if o not in off2line]
    if missing:
        raise SystemExit(f"{len(missing)} split offsets do not land on a corpus line start "
                         f"(e.g. {missing[:3]}) -- corpus_v5.jsonl has changed since the "
                         f"splits were frozen; do not train until this is resolved")
    excl = np.array(sorted(off2line[o] for o in excl_off), dtype=np.int64)

    out_dir = os.path.join(run, "splits")
    os.makedirs(out_dir, exist_ok=True)
    np.save(os.path.join(out_dir, "train_exclude_idx.npy"), excl)

    report = {
        "corpus": a.corpus,
        "corpus_lines": n_lines,
        "excluded_splits": sorted(want),
        "excluded_docs": int(excl.size),
        "trainable_docs": int(n_lines - excl.size),
        "trainable_fraction": round((n_lines - excl.size) / n_lines, 6),
        "per_split": {k: len(v) for k, v in sorted(per_split.items())},
        "per_domain": {k: len(v) for k, v in sorted(per_domain.items())},
        "sha256_corpus": common.sha256_file(a.corpus),
    }
    common.write_report(run, "train_mask.json", report)
    common.event(run, "train_mask", "built", excluded=int(excl.size),
                 trainable=int(n_lines - excl.size))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
