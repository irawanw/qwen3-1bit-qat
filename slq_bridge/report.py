"""python -m slq_bridge.report -- aggregate the ladder into a readable table.

Reads metrics_distribution.jsonl / metrics_task.jsonl / quantization.jsonl and
prints (and writes) the bpp-vs-retention picture with gate outcomes.
"""
import argparse
import json
import os

from . import common, metrics


def read_jsonl(path):
    if not os.path.exists(path):
        return []
    return [json.loads(l) for l in open(path)]


def build(run):
    dist = [r for r in read_jsonl(os.path.join(run, "metrics_distribution.jsonl"))
            if r.get("candidate_id") and "test" not in r]
    tasks = read_jsonl(os.path.join(run, "metrics_task.jsonl"))
    diag = [r for r in read_jsonl(os.path.join(run, "metrics_distribution.jsonl"))
            if r.get("test") == "matched_noise_control"]
    # last row wins per (candidate, split)
    latest = {}
    for r in dist:
        latest[(r["candidate_id"], r.get("eval_split"))] = r
    return list(latest.values()), tasks, diag


def dl_status(r):
    """Derive the DL verdict from the measured numbers.

    Rows written before `status` was tied to the DL gate may carry a status that
    was computed against the tighter W8 sanity thresholds, so the table recomputes
    it rather than trusting the stored string.
    """
    dl = (r["ear_full"] >= metrics.DL_GATE["ear_full"]
          and r["kl_full"] <= metrics.DL_GATE["kl_full"]
          and r["nll_ratio"] <= metrics.DL_GATE["nll_ratio"])
    if dl:
        return "DL-pass"
    return "near-lossless" if r["ear_full"] >= 0.97 and r["kl_full"] <= 0.03 else "lossy"


def fmt_table(rows):
    hdr = (f"{'candidate':<28} {'bits':>4} {'q_bpp':>7} {'whole_bpp':>9} {'EAR':>8} "
           f"{'KL':>9} {'NLL_r':>7} {'top1':>7} {'split':<18} {'status':<14}")
    lines = [hdr, "-" * len(hdr)]
    for r in sorted(rows, key=lambda x: (-x.get("bits", 0), x["candidate_id"])):
        lines.append(
            f"{r['candidate_id']:<28} {r.get('bits', 0):>4} "
            f"{r.get('effective_quantized_bpp', 0):>7.4f} "
            f"{r.get('effective_whole_model_bpp', 0):>9.4f} "
            f"{r['ear_full']:>8.5f} {r['kl_full']:>9.2e} {r['nll_ratio']:>7.5f} "
            f"{r['top1_agreement']:>7.5f} {str(r.get('eval_split')):<18} {dl_status(r):<14}")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default=None)
    a = ap.parse_args()
    run = common.resolve_run(a.run)
    rows, tasks, diag = build(run)

    print(f"\nRun: {run}\n")
    print("DISTRIBUTION LADDER")
    print(fmt_table(rows))
    print(f"\nDL gate: {metrics.DL_GATE}   W8 sanity: {metrics.W8_SANITY}")

    if diag:
        print("\nMATCHED-NOISE CONTROLS")
        for d in diag:
            print(f"  {d['candidate_id']}: quant EAR {d['quantized']['ear_full']:.5f} / "
                  f"KL {d['quantized']['kl_full']:.2e}  vs  matched-noise EAR "
                  f"{d['matched_noise']['ear_full']:.5f} / KL {d['matched_noise']['kl_full']:.2e}"
                  f"  -> {d['verdict']}")

    if tasks:
        print("\nTASK SCORES")
        base = next((t for t in tasks if t["label"] == "bf16_baseline"), None)
        for t in tasks:
            parts = []
            for k, v in sorted(t["mean_scores"].items()):
                s = f"{k}={v:.4f}"
                if base and k in base["mean_scores"] and base["mean_scores"][k]:
                    s += f" (R={v / base['mean_scores'][k]:.4f})"
                parts.append(s)
            print(f"  {t['label']:<28} seeds={t['seeds']} " + "  ".join(parts))
        blockers = tasks[-1].get("benchmark_blockers") or {}
        if blockers:
            print("\n  blocked benchmarks: " + ", ".join(sorted(blockers)))

    summary = {"run": run, "distribution": rows, "tasks": tasks, "diagnostics": diag,
               "dl_gate": metrics.DL_GATE, "w8_sanity_gate": metrics.W8_SANITY}
    common.write_report(run, "ladder_summary.json", summary)


if __name__ == "__main__":
    main()
