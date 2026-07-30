"""Distribution metrics: EAR, KL, NLL, top-1 agreement.

All sums and softmaxes run in FP32 even though inference is BF16.

EAR (expected acceptance rate) is the speculative-decoding acceptance
probability between the BF16 target and the candidate draft:

    EAR = sum_v min(p_teacher(v), p_student(v)) = 1 - TV(p_teacher, p_student)

`ear_full` uses the whole vocabulary and is therefore exactly 1.0 for identical
models -- that is the number the acceptance gate uses. `ear_top10` is the same
sum truncated to the teacher's top-10 support; it is bounded above by
`teacher_top10_mass` (~0.9 in practice), so it is reported for comparability
with the SLQ-style top-K accounting but is never gated on directly.

Student probabilities always use the student's full-vocabulary softmax
denominator, never a renormalized top-K denominator.
"""
import math

import torch

TOPK = 10


class DistributionAccumulator:
    """Streams (teacher_logits, student_logits, targets) chunks into FP32 sums."""

    def __init__(self, topk=TOPK):
        self.topk = topk
        self.seq_rows = []      # per-sequence metric dicts, for bootstrap CIs
        self._reset_seq()

    def _reset_seq(self):
        self._s = {k: 0.0 for k in (
            "ear_full", "ear_topk", "kl_full", "kl_topk", "topk_mass",
            "top1_agree", "nll_teacher", "nll_student", "disagree_margin")}
        self._n = 0
        self._n_disagree = 0

    @torch.no_grad()
    def add(self, t_logits, s_logits, targets=None, chunk=128):
        """t_logits/s_logits: [T, V] for the same teacher-forced positions.

        targets: [T] next-token ids for NLL, or None to skip NLL.
        """
        T = t_logits.shape[0]
        for i in range(0, T, chunk):
            tl = t_logits[i:i + chunk].float()
            sl = s_logits[i:i + chunk].float()
            tgt = None if targets is None else targets[i:i + chunk]

            t_logp = torch.log_softmax(tl, dim=-1)
            s_logp = torch.log_softmax(sl, dim=-1)
            t_p = t_logp.exp()
            s_p = s_logp.exp()
            n = tl.shape[0]

            self._s["ear_full"] += torch.minimum(t_p, s_p).sum(-1).sum().item()
            self._s["kl_full"] += (t_p * (t_logp - s_logp)).sum(-1).sum().item()

            tv, ti = t_p.topk(self.topk, dim=-1)
            sv = s_p.gather(-1, ti)
            self._s["topk_mass"] += tv.sum(-1).sum().item()
            self._s["ear_topk"] += torch.minimum(tv, sv).sum(-1).sum().item()
            tlp = t_logp.gather(-1, ti)
            slp = s_logp.gather(-1, ti)
            self._s["kl_topk"] += (tv * (tlp - slp)).sum(-1).sum().item()

            t_arg = t_logp.argmax(-1)
            s_arg = s_logp.argmax(-1)
            agree = (t_arg == s_arg)
            self._s["top1_agree"] += agree.sum().item()
            if (~agree).any():
                d = ~agree
                # how much teacher probability mass the candidate's choice gives up
                margin = t_p[d].gather(-1, t_arg[d, None]) - t_p[d].gather(-1, s_arg[d, None])
                self._s["disagree_margin"] += margin.sum().item()
                self._n_disagree += int(d.sum().item())

            if tgt is not None:
                self._s["nll_teacher"] += -t_logp.gather(-1, tgt[:, None]).sum().item()
                self._s["nll_student"] += -s_logp.gather(-1, tgt[:, None]).sum().item()

            self._n += n

    def end_sequence(self, **meta):
        """Close the current sequence and store its token-averaged metrics."""
        if self._n == 0:
            return None
        row = {k: v / self._n for k, v in self._s.items() if k != "disagree_margin"}
        row["disagree_margin"] = (self._s["disagree_margin"] / self._n_disagree
                                  if self._n_disagree else 0.0)
        row["n_tokens"] = self._n
        row["n_disagree"] = self._n_disagree
        row.update(meta)
        self.seq_rows.append(row)
        self._reset_seq()
        return row

    # ------------------------------------------------------------------ summary

    def summary(self, n_boot=1000, seed=20260726):
        """Token-weighted aggregates plus sequence-level bootstrap CIs."""
        if not self.seq_rows:
            return {}
        tot = sum(r["n_tokens"] for r in self.seq_rows)
        keys = ["ear_full", "ear_topk", "kl_full", "kl_topk", "topk_mass",
                "top1_agree", "nll_teacher", "nll_student"]
        out = {k: sum(r[k] * r["n_tokens"] for r in self.seq_rows) / tot for k in keys}
        out["n_tokens"] = tot
        out["n_sequences"] = len(self.seq_rows)
        nd = sum(r["n_disagree"] for r in self.seq_rows)
        out["n_disagree"] = nd
        out["disagree_margin"] = (
            sum(r["disagree_margin"] * r["n_disagree"] for r in self.seq_rows) / nd if nd else 0.0)
        out["nll_ratio"] = out["nll_student"] / out["nll_teacher"] if out["nll_teacher"] else float("nan")
        out["ppl_teacher"] = math.exp(min(out["nll_teacher"], 30))
        out["ppl_student"] = math.exp(min(out["nll_student"], 30))
        if n_boot > 0:
            out["ci"] = self._bootstrap(
                ["ear_full", "kl_full", "nll_student", "top1_agree"], n_boot, seed)
            out["by_domain"] = self._by_domain(keys)
        return out

    def _bootstrap(self, keys, n_boot, seed):
        g = torch.Generator().manual_seed(seed)
        w = torch.tensor([r["n_tokens"] for r in self.seq_rows], dtype=torch.float64)
        n = len(self.seq_rows)
        idx = torch.randint(0, n, (n_boot, n), generator=g)
        ci = {}
        for k in keys:
            v = torch.tensor([r[k] for r in self.seq_rows], dtype=torch.float64)
            num = (v * w)[idx].sum(1)
            den = w[idx].sum(1)
            b = (num / den).sort().values
            ci[k] = [float(b[int(0.025 * n_boot)]), float(b[int(0.975 * n_boot) - 1])]
        return ci

    def _by_domain(self, keys):
        doms = {}
        for r in self.seq_rows:
            doms.setdefault(r.get("domain", "unknown"), []).append(r)
        out = {}
        for d, rows in sorted(doms.items()):
            tot = sum(r["n_tokens"] for r in rows)
            out[d] = {k: sum(r[k] * r["n_tokens"] for r in rows) / tot for k in keys}
            out[d]["n_tokens"] = tot
            out[d]["n_sequences"] = len(rows)
            out[d]["nll_ratio"] = out[d]["nll_student"] / out[d]["nll_teacher"]
        return out


# ------------------------------------------------------------------ gates

DL_GATE = {"ear_full": 0.990, "kl_full": 0.010, "nll_ratio": 1.010}
W8_SANITY = {"ear_full": 0.995, "kl_full": 0.002}


def check_gate(summary, gate=None):
    """Returns (passed, per-metric detail). Thresholds are fixed before runs."""
    gate = gate or DL_GATE
    detail = {}
    ok = True
    for k, thr in gate.items():
        v = summary.get(k)
        good = v >= thr if k.startswith("ear") else v <= thr
        detail[k] = {"value": v, "threshold": thr, "pass": bool(good),
                     "direction": ">=" if k.startswith("ear") else "<="}
        ok = ok and bool(good)
    return ok, detail
