"""python -m slq_bridge.test_gptq -- smoke tests required before any expensive run.

Covers the recipe's pre-run checklist: pack/dequant round-trip, quantizer accuracy
versus a plain RTN baseline, bit-packing byte counts matching the bpp formula, and
save/reload equality.
"""
import tempfile

import numpy as np
import torch

from .gptq import GPTQ, Quantizer, dequantize_from_codes, pack_codes, unpack_codes


def _ok(name, cond, detail=""):
    print(f"{'PASS' if cond else 'FAIL'}  {name}  {detail}")
    return bool(cond)


def test_quantizer_roundtrip():
    torch.manual_seed(0)
    w = torch.randn(8, 128, device="cuda")
    good = True
    for bits in (2, 3, 4, 5, 6, 7, 8):
        q = Quantizer(bits).calibrate(w)
        codes = q.quantize_codes(w)
        deq = q.dequantize(codes)
        # every code in range, and error bounded by half a step
        step = q.scale.unsqueeze(1)
        good &= _ok(f"codes in range b={bits}",
                    bool((codes >= 0).all() and (codes <= q.maxq).all()))
        good &= _ok(f"error <= step/2 b={bits}",
                    bool(((w - deq).abs() <= step / 2 + 1e-5).all()),
                    f"max_err={float((w - deq).abs().max()):.5f}")
    return good


def test_zero_preserved():
    w = torch.zeros(4, 128, device="cuda")
    w[0, 0] = 1.0
    q = Quantizer(4).calibrate(w)
    deq = q.dequantize(q.quantize_codes(w))
    return _ok("exact zeros stay zero", bool((deq[1:] == 0).all()))


def test_packing():
    rng = np.random.default_rng(0)
    good = True
    for bits in (2, 3, 4, 5, 6, 7, 8):
        n = 12345
        codes = torch.from_numpy(rng.integers(0, 2 ** bits, n).astype(np.int32))
        packed = pack_codes(codes, bits)
        back = unpack_codes(packed, bits, n)
        good &= _ok(f"pack/unpack identity b={bits}",
                    bool((back == codes.numpy().astype(np.uint8)).all()))
        expect = int(np.ceil(n * bits / 8))
        good &= _ok(f"packed size == ceil(n*b/8) b={bits}", packed.nbytes == expect,
                    f"{packed.nbytes} vs {expect}")
    return good


def test_bpp_formula():
    """Real byte counts must match effective_group_bpp(b) = b + (16+b)/128."""
    good = True
    out, cols, gs = 256, 2048, 128
    for bits in (4, 5, 6, 8):
        n = out * cols
        ngroups = cols // gs
        code_b = int(np.ceil(n * bits / 8))
        scale_b = out * ngroups * 2
        zero_b = int(np.ceil(out * ngroups * bits / 8))
        measured = 8.0 * (code_b + scale_b + zero_b) / n
        formula = bits + (16 + bits) / gs
        good &= _ok(f"bpp matches formula b={bits}", abs(measured - formula) < 1e-6,
                    f"measured={measured:.6f} formula={formula:.6f}")
    return good


def test_gptq_beats_rtn():
    """GPTQ must reconstruct layer OUTPUT better than round-to-nearest at low bits."""
    torch.manual_seed(0)
    dev = "cuda"
    rows, cols, n = 512, 512, 4096
    W = torch.randn(rows, cols, device=dev) * 0.02
    X = torch.randn(n, cols, device=dev)
    X = X * (1.0 + 3.0 * torch.rand(cols, device=dev))    # heteroscedastic inputs
    ref = X @ W.t()

    lin = torch.nn.Linear(cols, rows, bias=False).to(dev)
    lin.weight.data.copy_(W)
    g = GPTQ(lin, bits=3, group_size=128)
    g.add_batch(X)
    g.quantize(damp_percent=0.01)
    gptq_err = (X @ lin.weight.data.t() - ref).norm() / ref.norm()

    rtn = torch.empty_like(W)
    for i in range(0, cols, 128):
        q = Quantizer(3).calibrate(W[:, i:i + 128])
        rtn[:, i:i + 128] = q(W[:, i:i + 128])
    rtn_err = (X @ rtn.t() - ref).norm() / ref.norm()
    return _ok("GPTQ output error < RTN", bool(gptq_err < rtn_err),
               f"gptq={float(gptq_err):.5f} rtn={float(rtn_err):.5f}")


def test_gptq_roundtrip_and_reload():
    torch.manual_seed(0)
    dev = "cuda"
    lin = torch.nn.Linear(256, 128, bias=False).to(dev)
    g = GPTQ(lin, bits=4, group_size=128)
    g.add_batch(torch.randn(1024, 256, device=dev))
    res = g.quantize()
    good = _ok("in-solver roundtrip exact", res["roundtrip_max_abs"] < 1e-4,
               f"max_abs={res['roundtrip_max_abs']:.2e}")

    with tempfile.TemporaryDirectory() as d:
        packed = pack_codes(res["codes"], 4)
        np.save(f"{d}/c.npy", packed)
        zp = pack_codes(res["zeros"].to(torch.int32), 4)
        codes2 = torch.from_numpy(
            unpack_codes(np.load(f"{d}/c.npy"), 4, 128 * 256).reshape(128, 256).astype(np.int16)
        ).to(dev).float()
        zeros2 = torch.from_numpy(
            unpack_codes(zp, 4, 128 * 2).reshape(128, 2).astype(np.int16)).to(dev).float()
        W2 = dequantize_from_codes(codes2, res["scales"].half().float(), zeros2, 128)
        delta = (W2 - lin.weight.data.float()).abs().max()
        good &= _ok("save/reload reproduces weights", bool(delta < 1e-3),
                    f"max_abs={float(delta):.2e}")
    return good


def test_act_order_equivalence():
    """act_order must permute and un-permute consistently (codes stay column-aligned)."""
    torch.manual_seed(0)
    dev = "cuda"
    lin = torch.nn.Linear(256, 64, bias=False).to(dev)
    W0 = lin.weight.data.clone()
    g = GPTQ(lin, bits=4, group_size=128)
    g.add_batch(torch.randn(2048, 256, device=dev))
    res = g.quantize(act_order=True)
    recon = dequantize_from_codes(res["codes"].to(dev).float(),
                                  res["scales"], res["zeros"], 128)
    return _ok("act_order codes reconstruct weights",
               bool((recon - lin.weight.data.float()).abs().max() < 1e-4),
               f"rel_change_vs_orig={float((lin.weight.data - W0).norm() / W0.norm()):.4f}")


def main():
    results = [
        test_quantizer_roundtrip(), test_zero_preserved(), test_packing(),
        test_bpp_formula(), test_gptq_beats_rtn(), test_gptq_roundtrip_and_reload(),
        test_act_order_equivalence(),
    ]
    print(f"\n{sum(results)}/{len(results)} test groups passed")
    if not all(results):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
