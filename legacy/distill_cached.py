"""Phase 2 of offline distillation: train the ternary student from cached teacher
top-K logits. Teacher is NOT loaded -> fits on ONE GPU.

KL is computed over the teacher's top-K only (the tail is ~0 anyway):
   kl = sum_k p_t[k] * (logp_t[k] - logp_s[k])
where logp_s[k] is the student's log-prob at the teacher's top-K indices.
"""
import argparse, sys, time
import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM

sys.path.insert(0, "/home/green-gpu/bonsai-pilot")
from ternary_qat import convert_to_ternary, freeze_non_ternary

MODEL = "/home/green-gpu/bonsai-reveng/models/qwen3-orig"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default="/home/green-gpu/bonsai-pilot/teacher_cache.npz")
    ap.add_argument("--minutes", type=float, default=10.0)
    ap.add_argument("--steps", type=int, default=0)          # 0 => run by wallclock --minutes
    ap.add_argument("--bs", type=int, default=4)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--dev", default="cuda:3")
    ap.add_argument("--log-every", type=int, default=25)
    ap.add_argument("--init", default="")
    ap.add_argument("--save", default="/home/green-gpu/bonsai-pilot/student_cached.pt")
    args = ap.parse_args()

    z = np.load(args.cache)
    ids_np, att_np, idx_np, val_np = z["ids"], z["att"], z["idx"], z["val"]
    N, L, K = z["meta"]
    print(f"[distill] cache {N} seqs, len {L}, top-{K}", flush=True)

    print(f"[distill] loading + ternarizing student on {args.dev} (teacher NOT loaded)", flush=True)
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16)
    model = convert_to_ternary(model)
    model = freeze_non_ternary(model)
    if args.init:
        sd = torch.load(args.init, map_location="cpu"); own = dict(model.named_parameters())
        for k, v in sd.items():
            if k in own: own[k].data.copy_(v.to(own[k].dtype))
        print("[distill] warm-started from", args.init)
    model = model.to(args.dev); model.train(); model.config.use_cache = False

    from bitsandbytes.optim import AdamW8bit
    params = [p for p in model.parameters() if p.requires_grad]
    opt = AdamW8bit(params, lr=args.lr, weight_decay=0.0, betas=(0.9, 0.95))

    ids_t = torch.from_numpy(ids_np).long()
    att_t = torch.from_numpy(att_np).bool()
    idx_t = torch.from_numpy(idx_np).long()
    val_t = torch.from_numpy(val_np.astype(np.float32))

    rng = np.random.default_rng(0)
    order = rng.permutation(N)
    ptr = 0
    def next_batch():
        nonlocal ptr, order
        if ptr + args.bs > N:
            order = rng.permutation(N); ptr = 0
        sel = order[ptr:ptr + args.bs]; ptr += args.bs
        return (ids_t[sel].to(args.dev), att_t[sel].to(args.dev),
                idx_t[sel].to(args.dev), val_t[sel].to(args.dev))

    losses, tok_count, t0 = [], 0, time.time()
    step = 0
    while True:
        ids, att, idx, tlogp = next_batch()
        tok_count += int(att.sum())
        slogits = model(ids, attention_mask=att).logits.float()
        slogp = F.log_softmax(slogits, dim=-1)
        slogp_k = torch.gather(slogp, -1, idx)          # [b, L, K] student logp at teacher's topk
        p_t = tlogp.exp()                                # [b, L, K] teacher probs (topk)
        kl = (p_t * (tlogp - slogp_k)).sum(-1)           # [b, L]
        loss = (kl * att.float()).sum() / att.float().sum().clamp_min(1)

        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        losses.append(loss.item())

        if step % args.log_every == 0:
            dt = time.time() - t0
            print(f"[step {step:5d}] kl {loss.item():.4f} (avg {np.mean(losses[-args.log_every:]):.4f}) "
                  f"| {tok_count/max(dt,1e-9):.0f} tok/s | peak {torch.cuda.max_memory_allocated(args.dev)/1e9:.1f}GB "
                  f"| {dt:.0f}s", flush=True)
        step += 1
        done = (args.steps and step >= args.steps) or (not args.steps and (time.time() - t0) >= args.minutes * 60)
        if done:
            break

    torch.save({n: p.detach().cpu() for n, p in model.named_parameters() if p.requires_grad}, args.save)
    dt = time.time() - t0
    print(f"\n[distill DONE] {step} steps in {dt:.0f}s | {tok_count} tok | {tok_count/dt:.0f} tok/s")
    print(f"[distill] kl first {np.mean(losses[:10]):.4f} -> last {np.mean(losses[-10:]):.4f} | saved {args.save}")


if __name__ == "__main__":
    main()
