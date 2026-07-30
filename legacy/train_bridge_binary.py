"""Bridge-to-binary healing for Qwen3-1.7B.

Training objective matches the previous pilot's useful part:
  KL to cached teacher top-K logits + next-token CE.

Forward path starts at q3.25 bridge dequantization and anneals to q1 binary,
then can continue with alpha pinned at 1.0 for hard-binary healing.
"""
import argparse
import math
import os
import signal
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, "/home/green-gpu/bonsai-pilot")
from lowbit_qat import convert_lowbit, freeze_for_lowbit, set_bridge_alpha, quant_error_report, choose_symmetric_nbit_shrink
from eval_probe import PROMPTS as EVAL_PROMPTS, score as eval_score

MODEL = "/home/green-gpu/bonsai-pilot/models/qwen3-orig"
SYS = "You are a helpful, precise assistant."
TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")


def bridge_bits_for_name(name):
    child = name.rsplit(".", 1)[-1]
    if child in ("q_proj", "k_proj", "v_proj", "o_proj", "down_proj"):
        return 4
    return 3


def atomic_save(obj, path):
    tmp = path + ".tmp"
    torch.save(obj, tmp)
    os.replace(tmp, path)


def load_cache(path):
    if os.path.isdir(path):
        ids = np.load(os.path.join(path, "ids.npy"), mmap_mode="r")
        att = np.load(os.path.join(path, "att.npy"), mmap_mode="r")
        idx = np.load(os.path.join(path, "idx.npy"), mmap_mode="r")
        val = np.load(os.path.join(path, "val.npy"), mmap_mode="r")
        meta = np.load(os.path.join(path, "meta.npy"))
        print(f"[bridge-train] mmap cache dir {path}", flush=True)
        return ids, att, idx, val, meta
    z = np.load(path)
    return z["ids"], z["att"], z["idx"], z["val"], z["meta"]


@torch.no_grad()
def collect_bridge_shrinks(model, ids_np, att_np, args):
    sums = {}
    counts = {}
    hooks = []

    def make_hook(name):
        def hook(_module, inputs, _output):
            x = inputs[0].detach().float()
            flat = x.reshape(-1, x.shape[-1])
            if name not in sums:
                sums[name] = torch.zeros(flat.shape[-1], device="cpu")
                counts[name] = 0
            sums[name] += flat.pow(2).sum(dim=0).cpu()
            counts[name] += flat.shape[0]
        return hook

    for name, module in model.named_modules():
        if isinstance(module, nn.Linear) and name.rsplit(".", 1)[-1] in TARGETS:
            hooks.append(module.register_forward_hook(make_hook(name)))

    model.eval()
    done = 0
    for i in range(min(args.calib_seqs, ids_np.shape[0])):
        n = int(att_np[i].sum())
        if n < 2:
            continue
        m = min(n, args.calib_len)
        ids = torch.from_numpy(ids_np[i:i + 1, :m].copy()).long().to(args.dev)
        att = torch.from_numpy(att_np[i:i + 1, :m].copy()).long().to(args.dev)
        model(ids, attention_mask=att, use_cache=False)
        done += 1
        if done % 25 == 0:
            print(f"[bridge-calib] activation stats {done}/{args.calib_seqs}", flush=True)

    for h in hooks:
        h.remove()

    stats = {name: (sums[name] / max(counts[name], 1)).clamp_min(1e-8) for name in sums}
    print(f"[bridge-calib] choosing q3 shrink buffers for {len(stats)} linears", flush=True)
    shrinks = {}
    bit_map = {}
    for name, module in model.named_modules():
        if isinstance(module, nn.Linear) and name in stats:
            bits = bridge_bits_for_name(name) if args.mixed_bridge else 3
            sh = choose_symmetric_nbit_shrink(module.weight.detach(), stats[name].to(module.weight.device), bits)
            if sh is not None:
                shrinks[name] = sh.cpu()
                bit_map[name] = bits
    print(f"[bridge-calib] prepared {len(shrinks)} shrink buffers from {done} seqs | mixed={args.mixed_bridge}", flush=True)
    model.train()
    return shrinks, bit_map


@torch.no_grad()
def quick_sample(model, tok, dev, prompt, max_new=64, tools=None):
    was_training = model.training
    model.eval()
    messages = [{"role": "system", "content": SYS}, {"role": "user", "content": prompt}]
    text = tok.apply_chat_template(messages, tools=tools, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    ids = tok(text, return_tensors="pt", add_special_tokens=False).input_ids.to(dev)
    out = model.generate(ids, max_new_tokens=max_new, do_sample=False, pad_token_id=tok.eos_token_id)
    if was_training:
        model.train()
    return tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--cache", default="/home/green-gpu/bonsai-pilot/teacher_cache_v6_npy")
    ap.add_argument("--ckpt", default="/home/green-gpu/bonsai-pilot/bridge_binary_heal.ckpt")
    ap.add_argument("--resume", action="store_true", default=True)
    ap.add_argument("--no-resume", dest="resume", action="store_false")
    ap.add_argument("--dev", default="cuda:0")
    ap.add_argument("--max-steps", type=int, default=100000)
    ap.add_argument("--bs", type=int, default=1)
    ap.add_argument("--grad-accum", type=int, default=1)
    ap.add_argument("--max-train-len", type=int, default=256)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--min-lr", type=float, default=2e-6)
    ap.add_argument("--warmup-steps", type=int, default=200)
    ap.add_argument("--kl-w", type=float, default=0.5)
    ap.add_argument("--lm-w", type=float, default=1.0)
    ap.add_argument("--binary-tokens", type=int, default=50_000_000,
                    help="real token count where bridge alpha reaches 1.0")
    ap.add_argument("--save-every", type=int, default=250)
    ap.add_argument("--log-every", type=int, default=25)
    ap.add_argument("--gen-every", type=int, default=1000)
    ap.add_argument("--calib-bridge", action="store_true",
                    help="collect activation stats and use calibrated q3 as alpha=0 bridge")
    ap.add_argument("--mixed-bridge", action="store_true",
                    help="use q4 for sensitive projections and q3 for gate/up at alpha=0")
    ap.add_argument("--calib-seqs", type=int, default=128)
    ap.add_argument("--calib-len", type=int, default=128)
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(args.model)
    ids_np, att_np, idx_np, val_np, meta_np = load_cache(args.cache)
    N, L, K = [int(x) for x in meta_np]
    tok_per_epoch = int(att_np.sum())
    print(f"[bridge-train] cache {N} seqs len {L} top-{K} | {tok_per_epoch} tok/epoch", flush=True)

    if args.calib_bridge:
        calib_model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16).to(args.dev)
        q3_shrinks, bridge_bits = collect_bridge_shrinks(calib_model, ids_np, att_np, args)
        # Calibration needs the FP model on GPU. Conversion duplicates every
        # target matrix into latent trainable parameters, so discard the GPU
        # calibration model and load a clean CPU copy for conversion.
        del calib_model
        torch.cuda.empty_cache()
        model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16)
    else:
        q3_shrinks, bridge_bits = None, None
        model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16)
    model = convert_lowbit(model, "bridge_binary", q3_shrinks=q3_shrinks, bridge_bits=bridge_bits)
    model = freeze_for_lowbit(model)
    model = model.to(args.dev)
    model.train()
    model.config.use_cache = False

    from bitsandbytes.optim import AdamW8bit
    params = [p for p in model.parameters() if p.requires_grad]
    opt = AdamW8bit(params, lr=args.lr, betas=(0.9, 0.95), weight_decay=0.0)

    ids_t = torch.from_numpy(ids_np).long()
    att_t = torch.from_numpy(att_np).bool()
    idx_t = torch.from_numpy(idx_np)
    val_t = torch.from_numpy(val_np)

    step, tok_count, losses = 0, 0, []
    rng = np.random.default_rng(123)
    if args.resume and os.path.exists(args.ckpt):
        ck = torch.load(args.ckpt, map_location="cpu")
        own = dict(model.named_parameters())
        for k, v in ck["model"].items():
            if k in own:
                own[k].data.copy_(v.to(own[k].dtype))
        try:
            opt.load_state_dict(ck["opt"])
            print("[bridge-train] optimizer restored", flush=True)
        except Exception as e:
            print(f"[bridge-train] optimizer restore skipped: {e}", flush=True)
        step = int(ck.get("step", 0))
        tok_count = int(ck.get("tok_count", 0))
        losses = list(ck.get("losses", []))[-2000:]
        rng.bit_generator.state = ck["rng"]
        print(f"[bridge-train] resumed {args.ckpt} @ step {step} tok {tok_count}", flush=True)
    else:
        print("[bridge-train] fresh start", flush=True)

    rows = quant_error_report(model)
    print(f"[bridge-train] initial quant_rel_rmse avg={sum(r[2] for r in rows)/len(rows):.4f}", flush=True)

    order = rng.permutation(N)
    ptr = 0

    def next_batch():
        nonlocal ptr, order
        if ptr + args.bs > N:
            order = rng.permutation(N)
            ptr = 0
        sel = order[ptr:ptr + args.bs]
        ptr += args.bs
        b_ids, b_att, b_idx, b_val = ids_t[sel], att_t[sel], idx_t[sel], val_t[sel]
        m = min(int(b_att.sum(dim=1).max().item()), args.max_train_len)
        return (
            b_ids[:, :m].to(args.dev),
            b_att[:, :m].to(args.dev),
            b_idx[:, :m].long().to(args.dev),
            b_val[:, :m].float().to(args.dev),
        )

    def lr_at(s):
        if s < args.warmup_steps:
            return args.lr * (s + 1) / max(args.warmup_steps, 1)
        prog = min(max((s - args.warmup_steps) / max(args.max_steps - args.warmup_steps, 1), 0.0), 1.0)
        return args.min_lr + 0.5 * (args.lr - args.min_lr) * (1 + math.cos(math.pi * prog))

    def save():
        atomic_save({
            "model": {n: p.detach().cpu() for n, p in model.named_parameters() if p.requires_grad},
            "opt": opt.state_dict(),
            "step": step,
            "tok_count": tok_count,
            "losses": losses[-2000:],
            "rng": rng.bit_generator.state,
        }, args.ckpt)

    stop = {"flag": False}
    def on_sig(signum, frame):
        print(f"[bridge-train] signal {signum}; saving", flush=True)
        stop["flag"] = True
    signal.signal(signal.SIGINT, on_sig)
    signal.signal(signal.SIGTERM, on_sig)

    t0 = time.time()
    accum = 0
    opt.zero_grad(set_to_none=True)
    print(f"[bridge-train] step {step}->{args.max_steps} binary_tokens={args.binary_tokens} kl_w={args.kl_w} lm_w={args.lm_w}", flush=True)
    while step < args.max_steps and not stop["flag"]:
        ids, att, idx, tlogp = next_batch()
        tok_count += int(att.sum())
        alpha = min(max(tok_count / max(args.binary_tokens, 1), 0.0), 1.0)
        set_bridge_alpha(model, alpha)

        out = model(ids, attention_mask=att)
        slogits = out.logits.float()
        slogp_k = torch.gather(slogits, -1, idx) - torch.logsumexp(slogits, dim=-1, keepdim=True)
        p_t = tlogp.exp()
        attf = att.float()
        kl_loss = ((p_t * (tlogp - slogp_k)).sum(-1) * attf).sum() / attf.sum().clamp_min(1)

        sh_logits = slogits[:, :-1, :]
        sh_labels = ids[:, 1:]
        sh_mask = attf[:, 1:]
        ce = F.cross_entropy(sh_logits.reshape(-1, sh_logits.size(-1)), sh_labels.reshape(-1), reduction="none").view(sh_labels.shape)
        lm_loss = (ce * sh_mask).sum() / sh_mask.sum().clamp_min(1)
        loss = args.kl_w * kl_loss + args.lm_w * lm_loss

        (loss / max(args.grad_accum, 1)).backward()
        accum += 1
        if accum % max(args.grad_accum, 1) == 0:
            lr = lr_at(step)
            for g in opt.param_groups:
                g["lr"] = lr
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            opt.zero_grad(set_to_none=True)
        losses.append((float(kl_loss.detach()), float(lm_loss.detach()), alpha))

        if step % args.log_every == 0:
            dt = time.time() - t0
            recent = losses[-args.log_every:]
            akl = np.mean([x[0] for x in recent])
            alm = np.mean([x[1] for x in recent])
            print(f"[step {step:6d}] kl {akl:.4f} | lm {alm:.4f} | alpha {alpha:.4f} | lr {lr_at(step):.2e} | {tok_count/max(dt,1e-9):.0f} tok/s | ep {tok_count/max(tok_per_epoch,1):.2f} | peak {torch.cuda.max_memory_allocated(args.dev)/1e9:.1f}GB", flush=True)

        if step > 0 and step % args.save_every == 0:
            save()
            print(f"[bridge-train] checkpoint {args.ckpt} @ step {step}", flush=True)

        if step > 0 and step % args.gen_every == 0:
            n_ok = n_scored = 0
            for item in EVAL_PROMPTS:
                ans = quick_sample(model, tok, args.dev, item["q"], tools=item.get("tools"))
                ok = eval_score(item, ans)
                if ok is not None:
                    n_scored += 1
                    n_ok += int(ok)
                tag = "" if ok is None else (" [OK]" if ok else " [X]")
                print(f"  [gen@{step} {item['cat']}]{tag} {item['q'][:50]!r} -> {ans[:120]!r}", flush=True)
            print(f"  [gen@{step}] scored {n_ok}/{n_scored}", flush=True)
            model.train()

        step += 1

    save()
    print(f"[bridge-train] stopped step={step} tok={tok_count} ckpt={args.ckpt}", flush=True)


if __name__ == "__main__":
    main()
