"""Zero-fraction (ternary sparsity) of a student ckpt -> the Bonsai 'settle' gauge.
Usage: python3 zerofrac.py full_train_settle.ckpt
"""
import torch, sys
G = 128
def tern(w):
    of, inf = w.shape
    if inf % G == 0:
        wg = w.view(of, inf//G, G); s = wg.abs().mean(-1, keepdim=True).clamp_min(1e-8)
        return torch.clamp(torch.round(wg/s), -1, 1).view(of, inf)
    s = w.abs().mean(-1, keepdim=True).clamp_min(1e-8)
    return torch.clamp(torch.round(w/s), -1, 1)
ck = torch.load(sys.argv[1], map_location="cpu")
ck = ck["model"] if "model" in ck else ck
projs = [("self_attn", p) for p in ("q_proj","k_proj","v_proj","o_proj")] + \
        [("mlp", p) for p in ("gate_proj","up_proj","down_proj")]
z = t = 0
for L in range(28):
    for sub, proj in projs:
        k = f"model.layers.{L}.{sub}.{proj}.weight"
        if k in ck:
            tw = tern(ck[k].float()); z += (tw == 0).sum().item(); t += tw.numel()
print(f"zero-fraction: {100*z/t:.2f}%   (RTN floor 31.6% | ours-scattered 31.2% | Bonsai target 39.9%)")
