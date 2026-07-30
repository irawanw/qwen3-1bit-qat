"""python -m slq_bridge.audit_prompts --prompts prompts_v6.jsonl --field q

Contamination-audit an arbitrary prompt/corpus file against every benchmark in the
evaluation suite, BEFORE spending GPU time generating answers for it.

`audit_contamination.py` re-checks the frozen splits; this checks new material. It reuses
`make_splits`' exact guard -- same blake2b-64 13-gram hashing, same `contaminated()` -- so
a prompt cleared here is cleared by the identical test that froze the splits.

Runs `guard_selftest` first as a positive control. A contamination filter that silently
matches nothing would pass every input, so "0 hits" is only meaningful once the guard has
been shown to catch known-dirty text.

Prompts that hit are written to <prompts>.contaminated.jsonl and a clean file to
<prompts>.clean.jsonl -- never edited in place.
"""
import argparse
import json
import os
from collections import Counter

from . import common
from .audit_contamination import load_extra_guard
from .make_splits import contaminated, guard_selftest, load_benchmark_guard


def full_guard(bench_dir):
    """Every benchmark in the suite, not just the ones present when splits were frozen.

    `load_benchmark_guard` covers GSM8K / HumanEval(+); ARC-C, MMLU-Pro and IFEval were
    added later and live in `load_extra_guard`. Auditing new science/academic prompts
    against only the first set would miss the exact benchmarks this material targets.
    """
    g = load_benchmark_guard(bench_dir)
    e = load_extra_guard(bench_dir)
    g["exact"] |= e["exact"]
    g["grams"] |= e["grams"]
    g["sources"] = {**g["sources"], **e["sources"]}
    return g


def arc_test_selftest(guard, bench_dir):
    """Positive control specific to this audit: ARC-C TEST must be flagged.

    ARC-C TRAIN is deliberately used as source material, so the one thing that must not
    silently pass is a TEST item. Verified explicitly rather than assumed.
    """
    p = os.path.join(bench_dir, "arc_challenge_test.jsonl")
    if not os.path.exists(p):
        return []
    q = json.loads(open(p).readline())["question"]
    return [{"case": "arc_challenge_test_verbatim", "flagged_as": contaminated(q, guard),
             "expected_flag": True, "pass": bool(contaminated(q, guard))}]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompts", required=True)
    ap.add_argument("--field", default="q", help="JSON field holding the text to check")
    ap.add_argument("--bench", default=os.path.join(common.PROJECT, "bench"))
    ap.add_argument("--run", default=None)
    ap.add_argument("--write-clean", action="store_true",
                    help="also write <prompts>.clean.jsonl with the surviving rows")
    a = ap.parse_args()

    run = common.resolve_run(a.run)
    guard = full_guard(a.bench)
    print(f"[audit] guard: {len(guard['exact']):,} exact hashes, {len(guard['grams']):,} "
          f"13-grams, from {guard['sources']}")

    # guard_selftest raises on failure and returns dict rows on success
    st = guard_selftest(guard, a.bench) + arc_test_selftest(guard, a.bench)
    failed = [r["case"] for r in st if not r["pass"]]
    print(f"[audit] guard self-test: {len(st) - len(failed)}/{len(st)} controls behaved")
    for r in st:
        print(f"    {'ok  ' if r['pass'] else 'FAIL'}  {r['case']}: {r['flagged_as']!r} "
              f"(want hit={r['expected_flag']})")
    if failed:
        raise SystemExit(f"guard self-test FAILED for {failed} -- a broken filter would "
                         f"clear everything; refusing to audit")

    rows, hits, clean = 0, [], []
    reasons = Counter()
    with open(a.prompts) as f:
        for line in f:
            d = json.loads(line)
            text = d.get(a.field, "")
            rows += 1
            r = contaminated(text, guard)
            if r:
                reasons[r] += 1
                hits.append({**d, "_reason": r})
            else:
                clean.append(d)

    base = a.prompts
    if hits:
        with open(base + ".contaminated.jsonl", "w") as f:
            for h in hits:
                f.write(json.dumps(h) + "\n")
    if a.write_clean:
        with open(base + ".clean.jsonl", "w") as f:
            for c in clean:
                f.write(json.dumps(c) + "\n")

    by_cat = Counter(h.get("cat", "?") for h in hits)
    report = {
        "prompts_file": a.prompts,
        "field": a.field,
        "rows_checked": rows,
        "benchmarks_checked": guard["sources"],
        "guard_selftest": st,
        "total_hits": len(hits),
        "hit_rate": round(len(hits) / max(rows, 1), 6),
        "reasons": dict(reasons),
        "hits_by_category": dict(by_cat),
        "examples": [{k: (str(v)[:200]) for k, v in h.items()} for h in hits[:20]],
        "verdict": "CLEAN" if not hits else "HITS FOUND -- drop them before generating",
    }
    common.write_report(run, f"contamination_{os.path.basename(a.prompts)}.json", report)
    common.event(run, "audit_prompts", "done", prompts=a.prompts, rows=rows,
                 hits=len(hits), verdict=report["verdict"])
    print(json.dumps({k: report[k] for k in
                      ("rows_checked", "total_hits", "hit_rate", "reasons",
                       "hits_by_category", "verdict")}, indent=2))
    if hits:
        print(f"\ncontaminated rows -> {base}.contaminated.jsonl")


if __name__ == "__main__":
    main()
