"""Reconcile: characterize Bonsai-vs-Qwen3 and Ours-vs-Qwen3 on the SAME two-way base.
Report, relative to Qwen3-ternary:
  sign-flip% (both nonzero, +1<->-1)
  prune%     (Qwen3 nonzero -> model zero)
  grow%      (Qwen3 zero -> model nonzero)
  total-change% (any ternary value differs)
  zero-fraction of each model
"""
import torch, glob
from safetensors import safe_open
G=128
def tern(w):
    of,inf=w.shape
    if inf%G==0:
        wg=w.view(of,inf//G,G); s=wg.abs().mean(-1,keepdim=True).clamp_min(1e-8)
        return torch.clamp(torch.round(wg/s),-1,1).view(of,inf)
    s=w.abs().mean(-1,keepdim=True).clamp_min(1e-8)
    return torch.clamp(torch.round(w/s),-1,1)
qh=[safe_open(s,"pt") for s in sorted(glob.glob("/home/green-gpu/bonsai-reveng/models/qwen3-orig/model-*.safetensors"))]
qmap={k:h for h in qh for k in h.keys()}
bh=safe_open("/home/green-gpu/bonsai-reveng/models/bonsai-unpacked/model.safetensors","pt"); bset=set(bh.keys())
ck=torch.load("/home/green-gpu/bonsai-pilot/full_train.ckpt",map_location="cpu")["model"]
def q(k): return qmap[k].get_tensor(k).float() if k in qmap else None
def b(k): return bh.get_tensor(k).float() if k in bset else None
def s(k): return ck[k].float() if k in ck else None
projs=[("self_attn",p) for p in("q_proj","k_proj","v_proj","o_proj")]+[("mlp",p) for p in("gate_proj","up_proj","down_proj")]

def characterize(getter,name):
    flip=prune=grow=change=bothnz=qnz=zeros=tot=0
    for L in range(28):
        for sub,proj in projs:
            k=f"model.layers.{L}.{sub}.{proj}.weight"
            ow,xw=q(k),getter(k)
            if ow is None or xw is None: continue
            to,tx=tern(ow),tern(xw)
            qn=(to!=0); xn=(tx!=0)
            bn=qn&xn
            flip+=((to!=tx)&bn).sum().item()
            prune+=(qn&~xn).sum().item()
            grow+=(~qn&xn).sum().item()
            change+=(to!=tx).sum().item()
            bothnz+=bn.sum().item(); qnz+=qn.sum().item()
            zeros+=(tx==0).sum().item(); tot+=tx.numel()
    print(f"{name:16s} | signflip(both-nz) {100*flip/bothnz:5.2f}% | prune(nz->0) {100*prune/qnz:5.2f}% | "
          f"grow(0->nz) {100*grow/(tot-qnz):5.2f}% | any-change {100*change/tot:5.2f}% | zeros {100*zeros/tot:5.1f}%")

print("all vs original Qwen3 (ternary absmean-g128); Qwen3 own zero-fraction below")
qz=qt=0
for L in range(28):
    for sub,proj in projs:
        k=f"model.layers.{L}.{sub}.{proj}.weight"; ow=q(k)
        if ow is None: continue
        to=tern(ow); qz+=(to==0).sum().item(); qt+=to.numel()
print(f"{'Qwen3-RTN':16s} | (reference)                                                              zeros {100*qz/qt:5.1f}%")
characterize(b,"BONSAI")
characterize(s,"OUR STUDENT")
