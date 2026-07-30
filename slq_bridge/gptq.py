"""Asymmetric weight-only GPTQ with group-wise scales/zero-points.

Reconstruction of Frantar et al., GPTQ (arXiv:2210.17323): quantize the columns
of each weight matrix one at a time, and after each column push the quantization
error onto the not-yet-quantized columns through the inverse Hessian of the
layer's calibration inputs.

Deviations from the reference implementation are deliberate and listed here:
  * asymmetric (min/max + zero point) rather than symmetric quantization, per the
    recipe and the SLQ setup;
  * `static_groups=True` -- group quantizer parameters are computed on the
    original column order before any activation reordering, so a group always
    covers the same 128 physical columns it will be dequantized with;
  * FP32 throughout the Hessian, Cholesky and error propagation.
"""
import math

import torch


class Quantizer:
    """Per-output-row asymmetric integer quantizer for one group of columns."""

    def __init__(self, bits):
        self.bits = bits
        self.maxq = 2 ** bits - 1
        self.scale = None
        self.zero = None

    def calibrate(self, w):
        """w: [out, group] FP32. One scale/zero per output row."""
        xmin = w.min(dim=1).values
        xmax = w.max(dim=1).values
        # Keep 0 representable so an all-zero column stays exactly zero.
        xmin = torch.minimum(xmin, torch.zeros_like(xmin))
        xmax = torch.maximum(xmax, torch.zeros_like(xmax))
        dead = (xmin == 0) & (xmax == 0)
        xmax[dead] = 1.0
        self.scale = (xmax - xmin) / self.maxq
        self.zero = torch.round(-xmin / self.scale)
        return self

    def quantize_codes(self, w):
        """w: [out, k] -> integer codes in [0, maxq]."""
        s = self.scale.unsqueeze(1)
        z = self.zero.unsqueeze(1)
        return torch.clamp(torch.round(w / s) + z, 0, self.maxq)

    def dequantize(self, q):
        s = self.scale.unsqueeze(1)
        z = self.zero.unsqueeze(1)
        return s * (q - z)

    def __call__(self, w):
        return self.dequantize(self.quantize_codes(w))


class GPTQ:
    """Accumulates a layer's input Hessian, then quantizes its weight in place."""

    def __init__(self, layer, bits, group_size=128):
        self.layer = layer
        self.bits = bits
        self.group_size = group_size
        W = layer.weight.data
        self.rows, self.columns = W.shape          # [out, in]
        self.H = torch.zeros((self.columns, self.columns), dtype=torch.float32,
                             device=W.device)
        self.nsamples = 0

    def add_batch(self, inp):
        """inp: [..., in] activations entering this linear."""
        x = inp.reshape(-1, inp.shape[-1]).t().float()   # [in, tokens]
        n = x.shape[1]
        self.H *= self.nsamples / (self.nsamples + n)
        self.nsamples += n
        x = x * math.sqrt(2 / self.nsamples)
        self.H += x @ x.t()

    @torch.no_grad()
    def quantize(self, damp_percent=0.01, act_order=False, blocksize=128):
        W = self.layer.weight.data.clone().float()      # [out, in]
        H = self.H
        dead = torch.diag(H) == 0
        H[dead, dead] = 1
        W[:, dead] = 0

        # static groups: quantizer parameters from the ORIGINAL column order
        n_groups = (self.columns + self.group_size - 1) // self.group_size
        groups = []
        for g in range(n_groups):
            lo = g * self.group_size
            hi = min(lo + self.group_size, self.columns)
            groups.append(Quantizer(self.bits).calibrate(W[:, lo:hi]))

        perm = invperm = None
        if act_order:
            perm = torch.argsort(torch.diag(H), descending=True)
            W = W[:, perm]
            H = H[perm][:, perm]
            invperm = torch.argsort(perm)

        damp = damp_percent * torch.mean(torch.diag(H))
        H[range(self.columns), range(self.columns)] += damp
        H = torch.linalg.cholesky(H)
        H = torch.cholesky_inverse(H)
        H = torch.linalg.cholesky(H, upper=True)
        Hinv = H

        Q = torch.zeros_like(W)
        codes = torch.zeros(self.rows, self.columns, dtype=torch.int32, device=W.device)
        losses = torch.zeros(self.rows, device=W.device)

        for i1 in range(0, self.columns, blocksize):
            i2 = min(i1 + blocksize, self.columns)
            W1 = W[:, i1:i2].clone()
            Q1 = torch.zeros_like(W1)
            C1 = torch.zeros_like(W1, dtype=torch.int32)
            Err1 = torch.zeros_like(W1)
            Hinv1 = Hinv[i1:i2, i1:i2]

            for j in range(i2 - i1):
                col = i1 + j
                orig_col = int(perm[col]) if act_order else col
                quant = groups[orig_col // self.group_size]
                w = W1[:, j]
                d = Hinv1[j, j]
                c = quant.quantize_codes(w.unsqueeze(1)).squeeze(1)
                q = quant.dequantize(c.unsqueeze(1)).squeeze(1)
                Q1[:, j] = q
                C1[:, j] = c.to(torch.int32)
                losses += (w - q) ** 2 / d ** 2
                err = (w - q) / d
                W1[:, j:] -= err.unsqueeze(1) @ Hinv1[j, j:].unsqueeze(0)
                Err1[:, j] = err

            Q[:, i1:i2] = Q1
            codes[:, i1:i2] = C1
            W[:, i2:] -= Err1 @ Hinv[i1:i2, i2:]

        if act_order:
            Q = Q[:, invperm]
            codes = codes[:, invperm]

        scales = torch.stack([g.scale for g in groups], dim=1)   # [out, n_groups]
        zeros = torch.stack([g.zero for g in groups], dim=1)     # [out, n_groups]

        # Round-trip check: codes+scales+zeros must reproduce Q exactly, since that
        # is what a deployed kernel would dequantize. Done before the BF16 cast.
        recon = dequantize_from_codes(codes, scales, zeros, self.group_size)
        roundtrip_max_abs = float((recon - Q).abs().max().item())

        self.layer.weight.data.copy_(Q.to(self.layer.weight.dtype))
        return {
            "codes": codes.to(torch.uint8) if self.bits <= 8 else codes,
            "scales": scales, "zeros": zeros,
            "proxy_loss": float(losses.sum().item()),
            "n_groups": n_groups,
            "roundtrip_max_abs": roundtrip_max_abs,
        }

    def free(self):
        self.H = None
        torch.cuda.empty_cache()


def dequantize_from_codes(codes, scales, zeros, group_size):
    """Rebuild a weight matrix from integer codes + per-group scale/zero.

    codes: [out, in] ints; scales/zeros: [out, n_groups]. This is the reference
    a deployed kernel must match, and is used both for the round-trip check and
    for materializing a candidate at evaluation time.
    """
    out, cols = codes.shape
    n_groups = scales.shape[1]
    c = codes.float()
    rep = torch.repeat_interleave(
        torch.arange(n_groups, device=codes.device), group_size)[:cols]
    s = scales[:, rep]
    z = zeros[:, rep]
    return s * (c - z)


# ------------------------------------------------------------------ bit packing

def pack_codes(codes, bits):
    """Pack integer codes into a true b-bit stream (uint8), so byte counts are real."""
    import numpy as np
    flat = codes.reshape(-1).cpu().numpy().astype(np.uint8)
    if bits == 8:
        return flat
    bitsmat = np.unpackbits(flat[:, None], axis=1)[:, 8 - bits:]   # [n, bits] MSB-first
    return np.packbits(bitsmat.reshape(-1))


def unpack_codes(packed, bits, n):
    import numpy as np
    if bits == 8:
        return packed[:n].astype(np.uint8)
    bitsflat = np.unpackbits(packed)[: n * bits].reshape(n, bits)
    pad = np.zeros((n, 8 - bits), dtype=np.uint8)
    return np.packbits(np.concatenate([pad, bitsflat], axis=1), axis=1).reshape(-1)
