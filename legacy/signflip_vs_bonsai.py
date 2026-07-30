import argparse, torch, sys
sys.path.insert(0, "/home/green-gpu/bonsai-pilot")
from safetensors import safe_open
G = 128

def ternarize(w):
    out_f, in_f = w.shape
    if in_f % G == 0:
        wg = w.view(out_f, in_f // G, G); s = wg.abs().mean(-1, keepdim=True).clamp_min(1e-8)
        return torch.clamp(torch.round(wg / s), -1, 1).view(out_f, in_f)
    s = w.abs().mean(-1, keepdim=True).clamp_min(1e-8)
    return torch.clamp(torch.round(w / s), -1, 1)

# original Qwen3 weights (sharded) -> build one key->tensor accessor
import glob
shards = sorted(glob.glob("/home/green-gpu/bonsai-reveng/models/qwen3-orig/model-*.safetensors"))
_handles = [safe_open(s, "pt") for s in shards]
_keymap = {}
for h in _handles:
    for k in h.keys():
        _keymap[k] = h
def orig_tensor(k):
    return _keymap[k].get_tensor(k).float() if k in _keymap else None

ap = argparse.ArgumentParser()
ap.add_argument("ckpt", nargs="?", default="/home/green-gpu/bonsai-pilot/full_train.ckpt")
args = ap.parse_args()

ck = torch.load(args.ckpt, map_location="cpu")
ck = ck["model"] if isinstance(ck, dict) and "model" in ck else ck

def student_w(layer, sub, proj):
    key = f"model.layers.{layer}.{sub}.{proj}.weight"
    return ck[key].float() if key in ck else None

projs = [("self_attn", p) for p in ("q_proj","k_proj","v_proj","o_proj")] + [("mlp", p) for p in ("gate_proj","up_proj","down_proj")]
tot_flip = 0.0; tot_nz = 0.0; per_layer = {}
for layer in range(28):
    lf = 0.0; lnz = 0.0
    for sub, proj in projs:
        k = f"model.layers.{layer}.{sub}.{proj}.weight"
        ow = orig_tensor(k)
        sw = student_w(layer, sub, proj)
        if ow is None or sw is None: continue
        t_orig = ternarize(ow)
        t_stud = ternarize(sw)
        both_nz = (t_orig != 0) & (t_stud != 0)
        flips = ((t_orig != t_stud) & both_nz).float().sum().item()  # sign differs where both nonzero
        nz = both_nz.float().sum().item()
        lf += flips; lnz += nz
    if lnz > 0:
        per_layer[layer] = 100.0 * lf / lnz
        tot_flip += lf; tot_nz += lnz

print(f"OUR STUDENT sign-flips vs original Qwen3 (ternary):  {100*tot_flip/tot_nz:.2f}%  avg")
print(f"BONSAI (reference, fully trained):                   13.2%  avg  (up to 23.8% deep)")
print()
xs = sorted(per_layer)
print("per-layer (early -> deep):")
print("  L00-06:", " ".join(f"{per_layer[l]:.1f}" for l in xs[:7]))
print("  L07-13:", " ".join(f"{per_layer[l]:.1f}" for l in xs[7:14]))
print("  L14-20:", " ".join(f"{per_layer[l]:.1f}" for l in xs[14:21]))
print("  L21-27:", " ".join(f"{per_layer[l]:.1f}" for l in xs[21:28]))
