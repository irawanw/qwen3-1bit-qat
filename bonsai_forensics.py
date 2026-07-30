"""Weight forensics: WHY did Bonsai repair reasoning and our recipe didn't?
Compare, per layer, referenced to original Qwen3 (all ternarized absmean-g128):
  - flip% : sign flips vs Qwen3 (Bonsai vs ours)
  - OVERLAP: of the positions Bonsai flipped, what fraction did WE also flip?
            vs the chance rate (our overall flip rate). If overlap ~= chance,
            our flips are aimed WRONG. If >> chance, we're aimed right but short.
  - agree-among-flips: where BOTH flipped, do we flip to the SAME sign as Bonsai?
  - zero-fraction (sparsity) per layer, Qwen3-RTN vs Bonsai vs ours
  - norm-weight drift from Qwen3 (Bonsai vs ours)
No GPU, no training.
"""
import torch, glob
from safetensors import safe_open
G = 128

def ternarize(w):
    of, inf = w.shape
    if inf % G == 0:
        wg = w.view(of, inf//G, G); s = wg.abs().mean(-1, keepdim=True).clamp_min(1e-8)
        return torch.clamp(torch.round(wg/s), -1, 1).view(of, inf)
    s = w.abs().mean(-1, keepdim=True).clamp_min(1e-8)
    return torch.clamp(torch.round(w/s), -1, 1)

# ---- accessors ----
qshards = sorted(glob.glob("/home/green-gpu/bonsai-reveng/models/qwen3-orig/model-*.safetensors"))
qh = [safe_open(s, "pt") for s in qshards]; qmap = {k: h for h in qh for k in h.keys()}
bh = safe_open("/home/green-gpu/bonsai-reveng/models/bonsai-unpacked/model.safetensors", "pt")
bmap = set(bh.keys())
ck = torch.load("/home/green-gpu/bonsai-pilot/full_train.ckpt", map_location="cpu")["model"]

def q(k):  return qmap[k].get_tensor(k).float() if k in qmap else None
def b(k):  return bh.get_tensor(k).float() if k in bmap else None
def s(k):  return ck[k].float() if k in ck else None

projs = [("self_attn", p) for p in ("q_proj","k_proj","v_proj","o_proj")] + \
        [("mlp", p) for p in ("gate_proj","up_proj","down_proj")]

print(f"{'L':>2} | {'B.flip%':>7} {'S.flip%':>7} | {'overlap':>7} {'chance':>6} {'ratio':>5} | {'agreeSign':>9} | {'zRTN%':>6} {'zBon%':>6} {'zStu%':>6}")
print("-"*92)
agg = {"bflip":0,"sflip":0,"both":0,"nz":0,"agree":0,"ov_num":0}
per=[]
for L in range(28):
    bflip=sflip=both_flip=nz=agree=0
    zr=zb=zs=zc=0
    for sub,proj in projs:
        k=f"model.layers.{L}.{sub}.{proj}.weight"
        ow,bw,sw=q(k),b(k),s(k)
        if ow is None or bw is None or sw is None: continue
        to,tb,ts=ternarize(ow),ternarize(bw),ternarize(sw)
        base=(to!=0)&(tb!=0)&(ts!=0)          # positions nonzero in all three -> fair comparison
        bf=(tb!=to)&base                        # Bonsai flipped here
        sf=(ts!=to)&base                        # we flipped here
        bflip+=bf.sum().item(); sflip+=sf.sum().item(); nz+=base.sum().item()
        both=bf&sf; both_flip+=both.sum().item()
        agree+=((ts==tb)&both).sum().item()     # among common flips, same target sign
        # sparsity (zero fraction) over full tensors
        zr+=(to==0).sum().item(); zb+=(tb==0).sum().item(); zs+=(ts==0).sum().item(); zc+=to.numel()
    if nz==0: continue
    bfp=100*bflip/nz; sfp=100*sflip/nz
    overlap=100*both_flip/max(bflip,1)          # P(we flipped | Bonsai flipped)
    chance=sfp                                   # if our flips independent, expect ~ our flip rate
    ratio=overlap/max(chance,1e-9)
    agreesign=100*agree/max(both_flip,1)
    per.append((L,bfp,sfp,overlap,chance,ratio,agreesign))
    print(f"{L:>2} | {bfp:7.2f} {sfp:7.2f} | {overlap:7.2f} {chance:6.2f} {ratio:5.2f} | {agreesign:9.1f} | {100*zr/zc:6.1f} {100*zb/zc:6.1f} {100*zs/zc:6.1f}")
    for kk,vv in [("bflip",bflip),("sflip",sflip),("both",both_flip),("nz",nz),("agree",agree)]:
        agg[kk]+=vv

# ---- norms drift ----
def norm_drift(getter):
    tot=0.0;n=0
    for L in range(28):
        for nm in ("input_layernorm","post_attention_layernorm"):
            k=f"model.layers.{L}.{nm}.weight"
            ow=q(k); xw=getter(k)
            if ow is None or xw is None: continue
            tot+=(xw-ow).abs().mean().item(); n+=1
    return tot/max(n,1)

print("-"*92)
BF=100*agg["bflip"]/agg["nz"]; SF=100*agg["sflip"]/agg["nz"]
OV=100*agg["both"]/max(agg["bflip"],1); AG=100*agg["agree"]/max(agg["both"],1)
print(f"AVG | B.flip {BF:.2f}%  S.flip {SF:.2f}% | overlap(P(we|Bonsai)) {OV:.2f}%  vs chance {SF:.2f}%  ratio {OV/SF:.2f}")
print(f"    | among common flips, we picked SAME sign as Bonsai: {AG:.1f}%")
print(f"    | norm drift from Qwen3:  Bonsai {norm_drift(b):.4f}   ours {norm_drift(s):.4f}")
print()
print("READ: ratio~1 => our flips land where Bonsai's do only by chance (WRONG aim).")
print("      ratio>>1 => right aim, just fewer (undertrained). agreeSign<60 => even shared flips point wrong.")
