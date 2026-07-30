"""python -m slq_bridge.analyze_block_flattening --ckpt <a.ckpt> <b.ckpt> ...

Tests the mechanism claim, rather than assuming it.

Q1_0_g128 keeps, per block of 128 weights along the input dim, one sign per weight plus
one shared FP16 scale. So the reconstruction error of a block is driven entirely by how
much the magnitudes VARY inside it: a block whose weights all have similar |w| loses
almost nothing (only signs mattered), while a block containing one dominant weight loses
the very thing that distinguished it.

If progressive binarization works the way the design says, training should reshape the
latent weights so that within-block magnitude spread NARROWS over the run -- the model
moving its information out of magnitudes (which 1 bit cannot hold) and into the sign
pattern (which it can).

Reported per checkpoint:
  cv         mean within-block coefficient of variation, std(|w|)/mean(|w|).
             Lower = flatter = more of the block survives binarization.
  rel_err    ||w - s*sign(w)|| / ||w||, the actual relative reconstruction error.
             This is the quantity that matters; cv is why it moves.
  kurtosis   within-block kurtosis of |w|; falls when dominant outliers are removed.

A NARROWING cv/rel_err across checkpoints supports the mechanism. Flat or widening
would mean the model is coping some other way, and the explanation in
reports/stage_b_binary_qat.md would need revising.
"""
import argparse
import json
import math
import os

import torch

G = 128


def block_stats(w, group=G, max_rows=4096):
    """w: [out, in] latent tensor. Returns (cv, rel_err, kurt) over its blocks."""
    if w.dim() != 2 or w.shape[1] % group:
        return None
    if w.shape[0] > max_rows:                     # subsample rows, deterministically
        idx = torch.linspace(0, w.shape[0] - 1, max_rows).long()
        w = w[idx]
    wg = w.float().view(w.shape[0], -1, group)
    a = wg.abs()
    mean = a.mean(-1, keepdim=True).clamp_min(1e-12)
    std = a.std(-1, keepdim=True)
    cv = (std / mean).mean().item()
    # exact Q1_0_g128 reconstruction error, using the deployment scale (absmean)
    recon = mean * torch.sign(wg)
    rel = ((wg - recon).pow(2).sum().sqrt() / wg.pow(2).sum().sqrt().clamp_min(1e-12)).item()
    z = (a - mean) / std.clamp_min(1e-12)
    kurt = (z.pow(4).mean(-1)).mean().item()
    return cv, rel, kurt


def analyze(path, limit_tensors=None):
    ck = torch.load(path, map_location="cpu")
    sd = ck["model"] if "model" in ck else ck
    per, n = {}, 0
    agg = [0.0, 0.0, 0.0, 0]
    for name, t in sd.items():
        if not name.endswith(".weight") or t.dim() != 2:
            continue
        st = block_stats(t)
        if st is None:
            continue
        per[name] = {"cv": st[0], "rel_err": st[1], "kurtosis": st[2],
                     "shape": list(t.shape)}
        agg[0] += st[0]; agg[1] += st[1]; agg[2] += st[2]; agg[3] += 1
        n += 1
        if limit_tensors and n >= limit_tensors:
            break
    k = max(agg[3], 1)
    return {"ckpt": path, "step": int(ck.get("step", -1)), "phase": ck.get("phase"),
            "n_tensors": agg[3], "cv": agg[0] / k, "rel_err": agg[1] / k,
            "kurtosis": agg[2] / k, "per_tensor": per}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", nargs="+", required=True)
    ap.add_argument("--limit-tensors", type=int, default=None)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    rows = []
    print(f"{'step':>7} {'phase':>7} {'tensors':>8} {'cv':>8} {'rel_err':>9} {'kurtosis':>9}")
    for p in a.ckpt:
        if not os.path.exists(p):
            print(f"  missing: {p}")
            continue
        r = analyze(p, a.limit_tensors)
        rows.append(r)
        ph = "-" if r["phase"] is None else f"{float(r['phase']):.2f}"
        print(f"{r['step']:7d} {ph:>7} {r['n_tensors']:8d} {r['cv']:8.4f} "
              f"{r['rel_err']:9.4f} {r['kurtosis']:9.3f}")

    if len(rows) >= 2:
        f, l = rows[0], rows[-1]
        print(f"\ncv       {f['cv']:.4f} -> {l['cv']:.4f}  "
              f"({100*(l['cv']-f['cv'])/f['cv']:+.1f}%)")
        print(f"rel_err  {f['rel_err']:.4f} -> {l['rel_err']:.4f}  "
              f"({100*(l['rel_err']-f['rel_err'])/f['rel_err']:+.1f}%)")
        print("\nNARROWING supports the stated mechanism (information moving from "
              "magnitudes into signs);\nflat or widening would mean the model is coping "
              "some other way and the write-up needs revising.")
    if a.out:
        with open(a.out, "w") as fh:
            json.dump([{k: v for k, v in r.items() if k != "per_tensor"} for r in rows], fh, indent=2)
        print(f"\nwrote {a.out}")


if __name__ == "__main__":
    main()
