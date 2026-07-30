"""python -m slq_bridge.measure_sensitivity -- Phase 3 step 1.

Implements the execution prompt's multi-bitwidth Shapley procedure:

  for each target bit b < 8:
      start with every group at 8 bits
      sample a deterministic permutation of the 112 groups
      switch each group 8 -> b one at a time
      after each switch measure EAR and KL on allocation_calib
      attribute the marginal change to the switched group
  average each (group, bit) marginal over permutations

Convergence rule (the paper does not publish a permutation count): start at 8
permutations, repeat at 16, go to 32 only if the top/bottom sensitivity quartiles
have Spearman rank correlation below 0.90 between the two, or if a trial allocation
changes by more than 10% of groups.

Cost control: the marginal signal is a *ranking*, not a gate, so it is measured with
truncated metrics over the teacher's top-K on a fixed subset of `allocation_calib`.
The teacher's top-K is cached once (a few MB); each evaluation is then a single
student forward pass. Final candidates are always re-measured with the full-vocabulary
gate metrics in eval_distribution.
"""
import argparse
import json
import os
import time

import numpy as np
import torch

from . import common, runner
from .gptq import dequantize_from_codes
from .quantize_gptq import _load_packed

TOPK = 64


def group_key(layer, gname):
    return f"L{layer:02d}.{gname}"


def load_groups(run):
    """{group_key: [tensor names]} from the model audit -- 112 groups."""
    audit = json.load(open(os.path.join(run, "reports", "model_audit.json")))
    return {k: [t.rsplit(".weight", 1)[0] for t in v["tensors"]]
            for k, v in audit["allocation_groups"].items()}, audit


class CandidatePool:
    """Holds dequantized weights for every available bitwidth, on CPU.

    Packed codes are small (1.4 GB at 8 bits, less below), so all bitwidths fit in
    host RAM and a group swap is a host->device copy rather than a re-quantization.
    """

    def __init__(self, run, bits_list, prefer_actorder=True):
        self.run = run
        self.by_bits = {}
        models_dir = os.path.join(run, "models")
        for b in bits_list:
            cands = [f"w{b}_g128_asym_actorder", f"w{b}_g128_asym"]
            if not prefer_actorder:
                cands.reverse()
            for c in cands:
                p = os.path.join(models_dir, c, "meta.json")
                if os.path.exists(p):
                    self.by_bits[b] = {"dir": os.path.join(models_dir, c),
                                       "meta": json.load(open(p))}
                    break
            if b not in self.by_bits:
                raise SystemExit(f"no materialized candidate for {b} bits")
        self.cache = {}

    def available_bits(self):
        return sorted(self.by_bits)

    def weight(self, bits, tname):
        """Dequantized FP16 weight for one tensor at one bitwidth (cached on CPU)."""
        key = (bits, tname)
        if key in self.cache:
            return self.cache[key]
        entry = self.by_bits[bits]
        t = entry["meta"]["tensors"][tname]
        out, cols = t["shape"]
        codes, scales, zeros = _load_packed(entry["dir"], tname, entry["meta"]["bits"],
                                            out, cols, t["n_groups"], "cpu")
        W = dequantize_from_codes(codes, scales, zeros,
                                  entry["meta"]["group_size"]).half()
        self.cache[key] = W
        return W

    def params(self, tname):
        b = self.available_bits()[0]
        t = self.by_bits[b]["meta"]["tensors"][tname]
        return t["shape"][0] * t["shape"][1]


@torch.no_grad()
def cache_teacher(model, tokens, device, topk=TOPK):
    """Teacher top-K log-probs, computed once. Small enough to hold on GPU."""
    out = []
    W = model.lm_head.weight.detach().float()
    for i in range(tokens.shape[0]):
        ids = tokens[i:i + 1].to(device)
        h = model.model(input_ids=ids).last_hidden_state[0, :-1]
        lp = torch.log_softmax(h.float() @ W.T, dim=-1)
        v, idx = lp.topk(topk, dim=-1)
        out.append((idx.contiguous(), v.contiguous(), ids[0, 1:].contiguous()))
        del h, lp
    return out


@torch.no_grad()
def measure(model, tcache, tokens, device, head_chunk=512):
    """Truncated EAR/KL against the cached teacher top-K. Ranking signal only."""
    W = model.lm_head.weight.detach().float()
    ear = kl = 0.0
    n = 0
    for i, (t_idx, t_lv, _) in enumerate(tcache):
        ids = tokens[i:i + 1].to(device)
        h = model.model(input_ids=ids).last_hidden_state[0, :-1]
        for c in range(0, h.shape[0], head_chunk):
            s_lp = torch.log_softmax(h[c:c + head_chunk].float() @ W.T, dim=-1)
            ti = t_idx[c:c + head_chunk]
            tv = t_lv[c:c + head_chunk].exp()
            sv = s_lp.gather(-1, ti).exp()
            ear += torch.minimum(tv, sv).sum().item()
            kl += (tv * (t_lv[c:c + head_chunk] - s_lp.gather(-1, ti))).sum().item()
            n += ti.shape[0]
            del s_lp
        del h
    return ear / n, kl / n


class GroupSwapper:
    """Applies per-group bitwidth choices to a live model."""

    def __init__(self, model, groups, pool, device):
        self.model = model
        self.groups = groups
        self.pool = pool
        self.device = device
        self.params = dict(model.named_parameters())
        self.current = {}

    def set_group(self, gkey, bits):
        if self.current.get(gkey) == bits:
            return
        for tname in self.groups[gkey]:
            W = self.pool.weight(bits, tname)
            p = self.params[f"{tname}.weight"]
            p.data.copy_(W.to(self.device, non_blocking=True).to(p.dtype))
        self.current[gkey] = bits

    def set_all(self, bits):
        for g in self.groups:
            self.set_group(g, bits)


def spearman(a, b):
    ra = np.argsort(np.argsort(a)).astype(float)
    rb = np.argsort(np.argsort(b)).astype(float)
    ra -= ra.mean(); rb -= rb.mean()
    d = np.sqrt((ra ** 2).sum() * (rb ** 2).sum())
    return float((ra * rb).sum() / d) if d else 0.0


def run_permutations(swapper, groups, pool, model, tcache, tokens, device,
                     bits_list, n_perm, seed, run, existing=None):
    """Returns {(gkey,bits): [marginal_kl,...]} accumulated over permutations."""
    keys = sorted(groups)
    marg = existing if existing is not None else {}
    t0 = time.time()
    for b in bits_list:
        for p in range(n_perm):
            rng = np.random.default_rng(seed + 1000 * b + p)
            order = list(rng.permutation(keys))
            swapper.set_all(8)
            prev_ear, prev_kl = measure(model, tcache, tokens, device)
            for j, gkey in enumerate(order):
                swapper.set_group(gkey, b)
                ear, kl = measure(model, tcache, tokens, device)
                marg.setdefault((gkey, b), []).append(kl - prev_kl)
                marg.setdefault((gkey, b, "ear"), []).append(prev_ear - ear)
                prev_ear, prev_kl = ear, kl
            common.event(run, "sensitivity", "permutation done", bits=b, perm=p,
                         elapsed_min=round((time.time() - t0) / 60, 1),
                         final_kl=round(prev_kl, 6))
    return marg


def summarize(marg, groups, bits_list, pool):
    rows = {}
    for gkey in sorted(groups):
        params = sum(pool.params(t) for t in groups[gkey])
        rows[gkey] = {"params": params, "by_bits": {}}
        for b in bits_list:
            v = marg.get((gkey, b), [])
            e = marg.get((gkey, b, "ear"), [])
            rows[gkey]["by_bits"][str(b)] = {
                "delta_kl_mean": float(np.mean(v)) if v else None,
                "delta_kl_std": float(np.std(v)) if v else None,
                "delta_ear_mean": float(np.mean(e)) if e else None,
                "n_samples": len(v),
            }
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=common.BASE_MODEL)
    ap.add_argument("--run", default=None)
    ap.add_argument("--split", default="allocation_calib")
    ap.add_argument("--n-seq", type=int, default=8)
    ap.add_argument("--seq-len", type=int, default=1024,
                    help="truncate calibration sequences; sensitivity is a ranking "
                         "signal so a 1024-token prefix is enough and halves cost")
    ap.add_argument("--suffix", default="", help="tag for sharded runs")
    ap.add_argument("--permutations", type=int, default=8)
    ap.add_argument("--bits", type=int, nargs="+", default=[2, 3, 4, 5, 6, 7])
    ap.add_argument("--seed", type=int, default=20260726)
    ap.add_argument("--resume-from", default=None,
                    help="previous sensitivity json, to extend 8 -> 16 permutations")
    a = ap.parse_args()

    run = common.resolve_run(a.run)
    device = "cuda"
    groups, audit = load_groups(run)
    common.event(run, "sensitivity", "start", n_groups=len(groups), bits=a.bits,
                 permutations=a.permutations, n_seq=a.n_seq, split=a.split)

    pool = CandidatePool(run, sorted(set(a.bits + [8])))
    common.event(run, "sensitivity", "candidate pool ready",
                 available_bits=pool.available_bits())

    tokens, _ = runner.load_split(run, a.split, limit=a.n_seq)
    tokens = tokens[:, :a.seq_len]
    model = common.load_model(a.model, seed=a.seed)
    tcache = cache_teacher(model, tokens, device)
    common.event(run, "sensitivity", "teacher top-K cached", topk=TOPK,
                 n_seq=int(tokens.shape[0]))

    swapper = GroupSwapper(model, groups, pool, device)
    marg = run_permutations(swapper, groups, pool, model, tcache, tokens, device,
                            a.bits, a.permutations, a.seed, run)
    rows = summarize(marg, groups, a.bits, pool)

    report = {"split": a.split, "n_sequences": int(tokens.shape[0]),
              "seq_len": int(tokens.shape[1]), "topk": TOPK,
              "permutations": a.permutations, "bits": a.bits, "seed": a.seed,
              "n_groups": len(groups),
              "metric_note": "truncated over teacher top-K; ranking signal only, "
                             "final candidates use full-vocabulary gate metrics",
              "groups": rows}
    name = f"sensitivity_p{a.permutations}{a.suffix}.json"
    common.write_report(run, name, report)
    common.event(run, "sensitivity", "done", permutations=a.permutations, report=name)

    # quick look: most and least sensitive groups at 4 bits
    b = "4" if 4 in a.bits else str(a.bits[0])
    rank = sorted(rows.items(), key=lambda kv: -(kv[1]["by_bits"][b]["delta_kl_mean"] or 0))
    print(f"\nmost sensitive groups at {b} bits (delta KL):")
    for k, v in rank[:8]:
        print(f"  {k:16s} {v['by_bits'][b]['delta_kl_mean']:.3e}")
    print(f"least sensitive:")
    for k, v in rank[-8:]:
        print(f"  {k:16s} {v['by_bits'][b]['delta_kl_mean']:.3e}")


if __name__ == "__main__":
    main()
