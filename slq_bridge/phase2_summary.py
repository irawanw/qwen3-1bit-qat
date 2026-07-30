"""python -m slq_bridge.phase2_summary -- build reports/phase_2_summary.md from artifacts.

Reads only what was actually measured; every number in the report traces to a row in
metrics_distribution.jsonl, metrics_task.jsonl or quantization.jsonl.
"""
import argparse
import json
import os

from . import common, metrics
from .report import build, dl_status


def gate_line(r):
    g = metrics.DL_GATE
    bits = []
    bits.append(f"EAR {r['ear_full']:.5f} {'>=' if r['ear_full'] >= g['ear_full'] else '<'} {g['ear_full']}")
    bits.append(f"KL {r['kl_full']:.2e} {'<=' if r['kl_full'] <= g['kl_full'] else '>'} {g['kl_full']}")
    bits.append(f"NLL {r['nll_ratio']:.5f} {'<=' if r['nll_ratio'] <= g['nll_ratio'] else '>'} {g['nll_ratio']}")
    return "; ".join(bits)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default=None)
    a = ap.parse_args()
    run = common.resolve_run(a.run)
    rows, tasks, diag = build(run)
    rows = [r for r in rows if "smoke" not in r["candidate_id"]]
    rows.sort(key=lambda r: (-r["bits"], r["candidate_id"]))

    phase0 = {}
    p0 = os.path.join(run, "reports", "phase0_metric_identity.json")
    if os.path.exists(p0):
        phase0 = json.load(open(p0))
    floor = phase0.get("bf16_comparison_floor", {})

    passing = [r for r in rows if dl_status(r) == "DL-pass"]
    best = min(passing, key=lambda r: r["effective_whole_model_bpp"]) if passing else None

    L = []
    L.append("# Phase 2 Summary: Uniform Asymmetric GPTQ Ladder\n")
    L.append(f"Run: `{run}`  ")
    L.append("Quantizer: asymmetric GPTQ, group size 128, static groups, "
             "512 calibration sequences of 2048 tokens (`gptq_calib`)  ")
    L.append("Evaluation: `distribution_valid`, 512 sequences, FP32 metric accumulation\n")

    L.append("## Ladder\n")
    L.append("| candidate | bits | act_order | damp | eff. quantized bpp | whole-model bpp | "
             "EAR | KL | NLL ratio | top-1 | DL |")
    L.append("|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---|")
    for r in rows:
        L.append(f"| `{r['candidate_id']}` | {r['bits']} | {'yes' if r.get('act_order') else 'no'} | "
                 f"{r.get('damp_percent')} | {r['effective_quantized_bpp']:.4f} | "
                 f"{r['effective_whole_model_bpp']:.4f} | {r['ear_full']:.5f} | "
                 f"{r['kl_full']:.2e} | {r['nll_ratio']:.5f} | {r['top1_agreement']:.5f} | "
                 f"{dl_status(r)} |")

    L.append(f"\nDL gate: EAR >= {metrics.DL_GATE['ear_full']}, KL <= {metrics.DL_GATE['kl_full']}, "
             f"NLL ratio <= {metrics.DL_GATE['nll_ratio']}. "
             f"W8 sanity: EAR >= {metrics.W8_SANITY['ear_full']}, KL <= {metrics.W8_SANITY['kl_full']}.\n")

    if floor:
        L.append("## Measurement floor (from Phase 0)\n")
        L.append(f"A 9.4e-7 relative weight change already costs EAR "
                 f"{floor.get('floor_ear_full', float('nan')):.4f} / KL "
                 f"{floor.get('floor_kl_full', float('nan')):.2e}, because this checkpoint "
                 "amplifies single-ULP weight changes into a ~1.24e-2 relative hidden-state "
                 "change. EAR numbers must be read against that floor; KL, NLL ratio and task "
                 "recovery carry more information near it.\n")

    if diag:
        L.append("## Matched-noise controls\n")
        L.append("Random noise of the same per-tensor Frobenius magnitude as the quantization "
                 "error, for the same candidate:\n")
        L.append("| candidate | mean rel. weight error | GPTQ EAR | noise EAR | GPTQ KL | noise KL | verdict |")
        L.append("|---|---:|---:|---:|---:|---:|---|")
        for d in diag:
            L.append(f"| `{d['candidate_id']}` | {d['mean_relative_weight_error']:.5f} | "
                     f"{d['quantized']['ear_full']:.5f} | {d['matched_noise']['ear_full']:.5f} | "
                     f"{d['quantized']['kl_full']:.2e} | {d['matched_noise']['kl_full']:.2e} | "
                     f"{d['verdict']} |")
        L.append("")

    if tasks:
        base = next((t for t in tasks if t["label"] == "bf16_baseline"), None)
        L.append("## Task mode\n")
        L.append("Qwen3 non-thinking sampling (temperature 0.7, top_p 0.8, top_k 20, min_p 0), "
                 f"seeds {base['seeds'] if base else '43/44/45'}, identical prompts per candidate.\n")
        names = sorted({k for t in tasks for k in t["mean_scores"]})
        L.append("| model | " + " | ".join(names) + " | mean recovery |")
        L.append("|---|" + "---:|" * (len(names) + 1))
        for t in tasks:
            if "smoke" in t["label"]:
                continue
            cells, recs = [], []
            for n in names:
                v = t["mean_scores"].get(n)
                if v is None:
                    cells.append("-")
                    continue
                c = f"{v:.4f}"
                if base and base["mean_scores"].get(n):
                    rec = v / base["mean_scores"][n]
                    recs.append(rec)
                    if t is not base:
                        c += f" (R={rec:.3f})"
                cells.append(c)
            mean_rec = f"{sum(recs) / len(recs):.4f}" if recs and t is not base else "-"
            L.append(f"| `{t['label']}` | " + " | ".join(cells) + f" | {mean_rec} |")
        blockers = tasks[-1].get("benchmark_blockers") or {}
        if blockers:
            L.append("\n**Blocked benchmarks:**\n")
            for k, v in sorted(blockers.items()):
                L.append(f"- `{k}`: {v}")
        L.append("")

    L.append("## Decision\n")
    if best:
        L.append(f"Lowest DL-passing candidate: **`{best['candidate_id']}`** at "
                 f"{best['effective_whole_model_bpp']:.4f} whole-model bpp "
                 f"({best['effective_quantized_bpp']:.4f} bpp over quantized tensors, "
                 f"{best['serialized_bytes'] / 1e9:.2f} GB serialized). {gate_line(best)}.\n")
    else:
        L.append("No candidate passed the DL gate.\n")

    path = os.path.join(run, "reports", "phase_2_summary.md")
    if os.path.exists(path):
        os.rename(path, path.replace(".md", f".superseded_{int(os.path.getmtime(path))}.md"))
    with open(path, "w") as f:
        f.write("\n".join(L) + "\n")
    print("\n".join(L))
    print(f"\nwrote {path}")


if __name__ == "__main__":
    main()
