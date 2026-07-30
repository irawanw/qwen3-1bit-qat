"""python -m slq_bridge.audit_contamination -- re-check frozen splits against benchmarks.

make_splits deduplicated against the benchmarks that were available when the splits
were frozen (GSM8K-test, HumanEval, HumanEval+). Benchmarks added to the evaluation
suite afterwards must be checked against the SAME frozen splits, because a split that
is clean for one benchmark is not automatically clean for another.

This re-reads every member document by its recorded offset and re-runs the exact and
13-gram tests. It never modifies the splits; a hit is a finding to report and act on,
not something to silently repair.
"""
import argparse
import json
import os
from collections import defaultdict

from . import common
from .make_splits import NGRAM, contaminated, ngrams, read_doc


def load_extra_guard(bench_dir):
    """Benchmarks added after the splits were frozen."""
    exact, grams, sources = set(), set(), {}

    def add(text, src):
        if not text:
            return
        exact.add(common.text_hash(text))
        grams.update(ngrams(text))
        sources[src] = sources.get(src, 0) + 1

    p = os.path.join(bench_dir, "arc_challenge_test.jsonl")
    if os.path.exists(p):
        for l in open(p):
            add(json.loads(l).get("question", ""), "arc_challenge_test")

    p = os.path.join(bench_dir, "ifeval.jsonl")
    if os.path.exists(p):
        for l in open(p):
            add(json.loads(l).get("prompt", ""), "ifeval")

    p = os.path.join(bench_dir, "mmlu_pro_test.jsonl")
    if os.path.exists(p):
        for l in open(p):
            add(json.loads(l).get("question", ""), "mmlu_pro_test")

    return {"exact": exact, "grams": grams, "sources": sources}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default=None)
    ap.add_argument("--bench", default=os.path.join(common.PROJECT, "bench"))
    a = ap.parse_args()

    run = common.resolve_run(a.run)
    guard = load_extra_guard(a.bench)
    common.event(run, "audit_contam", "guard built",
                 exact=len(guard["exact"]), grams=len(guard["grams"]),
                 sources=guard["sources"])

    src_dir = common.PROJECT
    hits, checked = [], 0
    per_split = defaultdict(lambda: {"documents": 0, "hits": 0})
    seen = set()
    with open(os.path.join(run, "splits.jsonl")) as f:
        for line in f:
            row = json.loads(line)
            for m in row["members"]:
                key = (m["source"], m["offset"])
                if key in seen:
                    continue
                seen.add(key)
                path = os.path.join(src_dir, m["source"]) if m["source"] != "cpt_text.jsonl" \
                    else os.path.join(src_dir, "bench", m["source"])
                text = read_doc(path, m["offset"], _len_for(path, m["offset"]))
                checked += 1
                per_split[row["split"]]["documents"] += 1
                reason = contaminated(text, guard)
                if reason:
                    per_split[row["split"]]["hits"] += 1
                    hits.append({"split": row["split"], "seq_id": row["seq_id"],
                                 "source": m["source"], "offset": m["offset"],
                                 "reason": reason, "excerpt": text[:300]})

    report = {
        "checked_documents": checked,
        "benchmarks_checked": guard["sources"],
        "ngram": NGRAM,
        "total_hits": len(hits),
        "per_split": dict(per_split),
        "hits": hits[:50],
        "verdict": "CLEAN" if not hits else "CONTAMINATION FOUND -- splits must be rebuilt",
    }
    common.write_report(run, "contamination_audit_added_benchmarks.json", report)
    common.event(run, "audit_contam", "done", checked=checked, hits=len(hits),
                 verdict=report["verdict"])
    print(json.dumps({k: report[k] for k in
                      ("checked_documents", "benchmarks_checked", "total_hits", "verdict")},
                     indent=2))


def _len_for(path, offset):
    """Length of the JSONL record starting at `offset`."""
    with open(path, "rb") as f:
        f.seek(offset)
        return len(f.readline())


if __name__ == "__main__":
    main()
