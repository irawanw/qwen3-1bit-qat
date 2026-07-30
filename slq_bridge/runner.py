"""Teacher-forced comparison loop shared by every distribution measurement.

The final lm_head projection is computed in FP32 from each model's own BF16
hidden state. The projection is mathematically the same either way, but a BF16
logit near 20 has a ULP of 0.125, which injects rounding noise into every
probability. Measured on a floor-probe perturbation, the BF16 head reports
KL 5.7e-4 / EAR 0.9938 where the FP32 head reports KL 2.3e-4 / EAR 0.9963 --
i.e. the BF16 head burns 2.4x of the KL resolution and half the EAR headroom
under the DL gate. Each model uses its OWN head weights, so a candidate with a
quantized embedding/head is still measured through its quantized head.
"""
import json
import os
import time

import numpy as np
import torch

from . import common
from .metrics import DistributionAccumulator


def load_split(run, split, limit=None):
    """Returns (tokens[N,L] int64 tensor, domains[N] list)."""
    arr = np.load(os.path.join(run, "splits", f"{split}.npy"))
    domains = []
    with open(os.path.join(run, "splits.jsonl")) as f:
        for line in f:
            r = json.loads(line)
            if r["split"] == split:
                domains.append(r["domain"])
    assert len(domains) == arr.shape[0], f"{len(domains)} meta rows vs {arr.shape[0]} token rows"
    if limit:
        arr, domains = arr[:limit], domains[:limit]
    return torch.from_numpy(arr.astype(np.int64)), domains


class Fp32Head:
    """Holds an FP32 copy of a model's output projection (1.24 GB for this vocab)."""

    def __init__(self, model):
        self.model = model
        self.W = model.lm_head.weight.detach().float()

    @torch.no_grad()
    def hidden(self, ids):
        return self.model.model(input_ids=ids).last_hidden_state[0, :-1]

    @torch.no_grad()
    def logits(self, h):
        return h.float() @ self.W.T


@torch.no_grad()
def compare(teacher, student, tokens, domains, run=None, phase="compare",
            label="", heartbeat_s=300, metric_chunk=128, head_chunk=512,
            teacher_head=None, student_head=None):
    """Teacher-force identical sequences through both models, accumulate FP32 metrics."""
    acc = DistributionAccumulator()
    dev = next(teacher.parameters()).device
    th = teacher_head or Fp32Head(teacher)
    sh = student_head or Fp32Head(student)
    t0 = time.time()
    last_beat = t0
    for i in range(tokens.shape[0]):
        ids = tokens[i:i + 1].to(dev)
        h_t = th.hidden(ids)
        h_s = sh.hidden(ids)
        targets = ids[0, 1:]
        # Project in chunks so only ~0.6 GB of FP32 logits is resident at a time.
        for c in range(0, h_t.shape[0], head_chunk):
            acc.add(th.logits(h_t[c:c + head_chunk]), sh.logits(h_s[c:c + head_chunk]),
                    targets[c:c + head_chunk], chunk=metric_chunk)
        acc.end_sequence(domain=domains[i], seq_id=i)
        del h_t, h_s
        now = time.time()
        if run is not None and (now - last_beat > heartbeat_s or i == tokens.shape[0] - 1):
            done = i + 1
            rate = done / (now - t0)
            partial = acc.summary(n_boot=0) if done else {}
            common.event(run, phase, "progress", label=label, seq=done,
                         total=int(tokens.shape[0]),
                         eta_min=round((tokens.shape[0] - done) / rate / 60, 1),
                         ear_full=round(partial.get("ear_full", 0), 6),
                         kl_full=round(partial.get("kl_full", 0), 8),
                         vram_mb=common.peak_vram_mb())
            last_beat = now
    out = acc.summary()
    out["runtime_seconds"] = round(time.time() - t0, 1)
    out["peak_vram_mb"] = common.peak_vram_mb()
    return out, acc
