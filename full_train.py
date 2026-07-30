"""Full, RESUMABLE ternary-QAT training for Qwen3-1.7B (single GPU).

Recipe (informed by the pilot):
  * distillation-ONLY degenerated into <think> spam at low token budgets;
  * the LM (next-token CE) objective restored basic coherence.
So we train a BLENDED objective on the cached teacher:
      loss = kl_w * KL(teacher_topk || student)  +  lm_w * CE(next-token)
The teacher is NOT loaded (its top-K logits are read from teacher_cache.npz),
so everything fits on ONE GPU.

RESUMABLE: every --save-every steps we atomically write a checkpoint holding
model weights + optimizer state + step + RNG + loss history. Re-launch with
--resume (default on) to continue exactly. Ctrl-C also saves before exiting,
so you can stop anytime.

Launch on GPU 2 ONLY:
    CUDA_VISIBLE_DEVICES=2 python full_train.py --resume
"""
import argparse, os, sys, time, signal, math
import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, "/home/green-gpu/bonsai-pilot")
from ternary_qat import convert_to_ternary, freeze_non_ternary
from eval_probe import PROMPTS as EVAL_PROMPTS, score as eval_score

MODEL = "/home/green-gpu/bonsai-reveng/models/qwen3-orig"


def atomic_save(obj, path):
    tmp = path + ".tmp"
    torch.save(obj, tmp)
    os.replace(tmp, path)  # atomic on same fs -> checkpoint never half-written


SYS = "You are a helpful, precise assistant."


@torch.no_grad()
def quick_sample(model, tok, dev, prompt, max_new=48, tools=None):
    """Generate DIRECTLY on the ternary (STE) training model. Does NOT mutate it --
    the earlier bake_for_inference() swapped modules in place and silently froze
    training after the first sample.

    Uses tok.apply_chat_template (same call teacher_selfdistill.py uses to build
    corpus_v5) rather than a hand-rolled prefix string -- a hand-rolled string
    previously differed from the canonical template by a stray newline, which is
    exactly the class of teacher/corpus mismatch that caused the earlier
    <think>-spam bug. Stops at <|im_end|>."""
    was_training = model.training
    prev_cache = model.config.use_cache
    model.eval(); model.config.use_cache = True
    messages = [{"role": "system", "content": SYS}, {"role": "user", "content": prompt}]
    text = tok.apply_chat_template(messages, tools=tools, tokenize=False,
                                    add_generation_prompt=True, enable_thinking=False)
    ids = tok(text, return_tensors="pt", add_special_tokens=False).input_ids.to(dev)
    im_end = tok.convert_tokens_to_ids("<|im_end|>")
    out = model.generate(ids, max_new_tokens=max_new, do_sample=False,
                         pad_token_id=tok.eos_token_id, eos_token_id=im_end)
    model.config.use_cache = prev_cache
    if was_training:
        model.train()
    return tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default="/home/green-gpu/bonsai-pilot/teacher_cache.npz")
    ap.add_argument("--ckpt", default="/home/green-gpu/bonsai-pilot/full_train.ckpt")
    ap.add_argument("--resume", action="store_true", default=True)
    ap.add_argument("--no-resume", dest="resume", action="store_false")
    ap.add_argument("--max-steps", type=int, default=200000)   # effectively "run until stopped"
    ap.add_argument("--bs", type=int, default=4)
    ap.add_argument("--lr", type=float, default=2e-4)          # PEAK lr (with schedule below)
    ap.add_argument("--kl-w", type=float, default=1.0)
    ap.add_argument("--lm-w", type=float, default=0.5)
    # ---- hidden-state (feature) distillation ----
    ap.add_argument("--hidden-prefix", default="",
                    help="prefix of teacher_hidden memmaps; empty = logit-only (old behaviour)")
    ap.add_argument("--hidden-w", type=float, default=1.0, help="weight on the per-layer relative-MSE term")
    ap.add_argument("--weight-decay", type=float, default=0.0,
                    help="AdamW decoupled weight decay -> shrinks latent weights -> more ternary zeros "
                         "(sparsity pressure, the Bonsai 'settle' signature). 0 = off (old behaviour).")
    # ---- LR schedule (warmup -> cosine) ----
    ap.add_argument("--warmup-steps", type=int, default=500)
    ap.add_argument("--min-lr", type=float, default=1e-5)
    ap.add_argument("--sched-start", type=int, default=-1,
                    help="absolute step where warmup begins; -1 = use the step we resume at")
    ap.add_argument("--sched-total", type=int, default=-1,
                    help="absolute step where cosine reaches min-lr; -1 = sched_start + 1e6")
    # ---- gradient accumulation ----
    ap.add_argument("--grad-accum", type=int, default=1, help="microsteps (examples) per optimizer step")
    ap.add_argument("--dev", default="cuda:0")   # launch with CUDA_VISIBLE_DEVICES=2
    ap.add_argument("--log-every", type=int, default=25)
    ap.add_argument("--save-every", type=int, default=250)
    ap.add_argument("--gen-every", type=int, default=1000)
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(MODEL)

    z = np.load(args.cache)
    ids_np, att_np, idx_np, val_np = z["ids"], z["att"], z["idx"], z["val"]
    N, L, K = [int(x) for x in z["meta"]]
    tok_per_epoch = int(att_np.sum())
    print(f"[full] cache {N} seqs, len {L}, top-{K} | {tok_per_epoch} real tok/epoch", flush=True)

    # ---- optional teacher hidden-state cache (per-layer feature distillation) ----
    # Ragged int8 memmaps written by cache_teacher.py --hidden-layers. Indexed by the
    # ORIGINAL example index via `h_off` (same corpus order as the logit cache, so
    # h_off[i+1]-h_off[i] == att row i real length -- verified at cache time).
    h_layers, h_off, h_q, h_s = [], None, {}, {}
    if args.hidden_prefix:
        hm = np.load(args.hidden_prefix + ".meta.npz")
        h_off = hm["offsets"]; h_layers = [int(x) for x in hm["layers"]]; hH = int(hm["H"])
        for Lyr in h_layers:
            h_q[Lyr] = np.load(f"{args.hidden_prefix}.L{Lyr}.i8", mmap_mode="r")
            h_s[Lyr] = np.load(f"{args.hidden_prefix}.L{Lyr}.scale.f16", mmap_mode="r")
        assert h_off[-1] == h_q[h_layers[0]].shape[0], "hidden offsets/memmap length mismatch"
        assert len(h_off) - 1 == N, "hidden cache seq count != logit cache seq count"
        print(f"[full] hidden cache: layers {h_layers}, H {hH}, {h_off[-1]:,} token-rows | "
              f"hidden_w {args.hidden_w}", flush=True)

    print(f"[full] loading + ternarizing student on {args.dev} (teacher NOT loaded)", flush=True)
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16)
    model = convert_to_ternary(model)
    model = freeze_non_ternary(model)
    model = model.to(args.dev)
    model.train()
    model.config.use_cache = False

    from bitsandbytes.optim import AdamW8bit
    params = [p for p in model.parameters() if p.requires_grad]
    opt = AdamW8bit(params, lr=args.lr, weight_decay=args.weight_decay, betas=(0.9, 0.95))

    ids_t = torch.from_numpy(ids_np).long()
    att_t = torch.from_numpy(att_np).bool()
    # keep idx (int32) and val (float16) in their NATIVE dtype -- up-converting the whole
    # cache to int64/float32 here doubles/quadruples RAM (OK at 80k, OOM-kills at 235k).
    # We cast only the tiny trimmed per-batch slice inside next_batch() instead.
    idx_t = torch.from_numpy(idx_np)
    val_t = torch.from_numpy(val_np)

    start_step, tok_count, losses = 0, 0, []
    rng = np.random.default_rng(0)
    if args.resume and os.path.exists(args.ckpt):
        ck = torch.load(args.ckpt, map_location="cpu")
        own = dict(model.named_parameters())
        for k, v in ck["model"].items():
            if k in own:
                own[k].data.copy_(v.to(own[k].dtype))
        try:
            opt.load_state_dict(ck["opt"])
            print("[full] optimizer state restored", flush=True)
        except Exception as e:
            print(f"[full] WARN: could not restore optimizer ({e}); continuing fresh", flush=True)
        start_step = int(ck.get("step", 0))
        tok_count = int(ck.get("tok_count", 0))
        losses = list(ck.get("losses", []))[-2000:]
        rng = np.random.default_rng()
        rng.bit_generator.state = ck["rng"]
        print(f"[full] RESUMED from {args.ckpt} at step {start_step} ({tok_count} tok so far)", flush=True)
    else:
        print("[full] fresh start (no checkpoint found)" if args.resume else "[full] fresh start (--no-resume)", flush=True)

    # restoring opt state (above) also restores the OLD weight_decay in its param_groups;
    # force our value so a resumed run actually gets the sparsity pressure we asked for.
    for g in opt.param_groups:
        g["weight_decay"] = args.weight_decay
    print(f"[full] weight_decay = {args.weight_decay} (sparsity pressure)", flush=True)

    if args.hidden_prefix and args.bs != 1:
        raise SystemExit("hidden-state distillation currently supports --bs 1 only "
                         "(ragged per-example hidden slices); use --bs 1")

    # schedule anchor: default to the step we (re)start at, so warmup happens at the
    # start of THIS phase; pass an explicit --sched-start so supervisor auto-resumes
    # don't restart warmup on every relaunch.
    sched_start = args.sched_start if args.sched_start >= 0 else start_step
    print(f"[full] lr schedule: peak {args.lr} warmup {args.warmup_steps} -> cosine to {args.min_lr} "
          f"| sched_start {sched_start} sched_total {args.sched_total} | grad_accum {args.grad_accum}", flush=True)

    order = rng.permutation(N)
    ptr = 0
    def next_batch():
        nonlocal ptr, order
        if ptr + args.bs > N:
            order = rng.permutation(N); ptr = 0
        sel = order[ptr:ptr + args.bs]; ptr += args.bs
        b_ids, b_att, b_idx, b_val = ids_t[sel], att_t[sel], idx_t[sel], val_t[sel]
        # trim to this batch's real max length -- cache pads every seq to the
        # global L (576), but most examples are far shorter (mean ~280); training
        # at the fixed 576 for every step wastes memory/compute on pure padding.
        m = int(b_att.sum(dim=1).max().item())
        b_ids, b_att = b_ids[:, :m], b_att[:, :m]
        b_idx = b_idx[:, :m].long()    # int32 -> int64 for gather(), tiny per-batch slice only
        b_val = b_val[:, :m].float()   # float16 -> float32 for exp(), tiny per-batch slice only
        return (b_ids.to(args.dev), b_att.to(args.dev), b_idx.to(args.dev),
                b_val.to(args.dev), sel, m)

    def teacher_hidden(ex_idx, m):
        """Dequantized teacher hidden targets for one example (bs=1). Returns dict
        layer -> float tensor [m, H] on the training device."""
        a = int(h_off[ex_idx]); b = a + m
        out = {}
        for Lyr in h_layers:
            q = torch.from_numpy(h_q[Lyr][a:b].copy()).float()               # [m,H]
            s = torch.from_numpy(h_s[Lyr][a:b].copy()).float()               # [m]
            out[Lyr] = (q * s[:, None]).to(args.dev)
        return out

    def lr_at(step):
        s0 = sched_start
        s1 = args.sched_total if args.sched_total > 0 else s0 + 1_000_000
        if step < s0 + args.warmup_steps:                # linear warmup
            return args.lr * max(step - s0 + 1, 1) / max(args.warmup_steps, 1)
        prog = (step - s0 - args.warmup_steps) / max(s1 - s0 - args.warmup_steps, 1)
        prog = min(max(prog, 0.0), 1.0)                  # cosine decay to min_lr
        return args.min_lr + 0.5 * (args.lr - args.min_lr) * (1 + math.cos(math.pi * prog))

    def save(step):
        atomic_save({
            "model": {n: p.detach().cpu() for n, p in model.named_parameters() if p.requires_grad},
            "opt": opt.state_dict(),
            "step": step, "tok_count": tok_count,
            "losses": losses[-2000:], "rng": rng.bit_generator.state,
        }, args.ckpt)

    stop = {"flag": False}
    def on_sig(signum, frame):
        print(f"\n[full] signal {signum} -> saving checkpoint then exiting...", flush=True)
        stop["flag"] = True
    signal.signal(signal.SIGINT, on_sig)
    signal.signal(signal.SIGTERM, on_sig)

    t0 = time.time()
    use_hidden = bool(args.hidden_prefix)
    G = max(args.grad_accum, 1)
    print(f"[full] training step {start_step} -> {args.max_steps} | kl_w {args.kl_w} lm_w {args.lm_w} "
          f"| hidden_w {args.hidden_w if use_hidden else 0} | save every {args.save_every} | Ctrl-C saves & exits", flush=True)
    step = start_step
    accum = 0
    opt.zero_grad(set_to_none=True)
    while step < args.max_steps and not stop["flag"]:
        ids, att, idx, tlogp, sel, m = next_batch()
        attf = att.float()
        tok_count += int(att.sum())

        out = model(ids, attention_mask=att, output_hidden_states=use_hidden)
        slogits = out.logits.float()

        # KL over teacher top-K (positions predict next token; no shift, matches cache)
        slogp = F.log_softmax(slogits, dim=-1)
        slogp_k = torch.gather(slogp, -1, idx)
        p_t = tlogp.exp()
        kl = (p_t * (tlogp - slogp_k)).sum(-1)
        kl_loss = (kl * attf).sum() / attf.sum().clamp_min(1)

        # LM next-token CE (shifted), pad-masked -> coherence signal
        sh_logits = slogits[:, :-1, :]
        sh_labels = ids[:, 1:]
        sh_mask = attf[:, 1:]
        ce = F.cross_entropy(sh_logits.reshape(-1, sh_logits.size(-1)),
                             sh_labels.reshape(-1), reduction="none").view(sh_labels.shape)
        lm_loss = (ce * sh_mask).sum() / sh_mask.sum().clamp_min(1)

        loss = args.kl_w * kl_loss + args.lm_w * lm_loss

        # per-layer relative-MSE feature distillation (match ternary student's residual
        # stream to the FP16 teacher's at each cached layer). Relative == scale-invariant
        # per layer, so one hidden_w works across layers of very different magnitude.
        hid_loss = torch.zeros((), device=args.dev)
        if use_hidden:
            th = teacher_hidden(int(sel[0]), m)          # bs=1: one example
            for Lyr in h_layers:
                s_h = out.hidden_states[Lyr + 1][0, :m].float()   # [m,H]
                t_h = th[Lyr]                                     # [m,H]
                hid_loss = hid_loss + ((s_h - t_h) ** 2).mean() / (t_h ** 2).mean().clamp_min(1e-8)
            hid_loss = hid_loss / len(h_layers)
            loss = loss + args.hidden_w * hid_loss

        # gradient accumulation: scale so the summed grads == mean over the window
        (loss / G).backward()
        accum += 1
        if accum % G == 0:
            lr = lr_at(step)
            for g in opt.param_groups:
                g["lr"] = lr
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            opt.zero_grad(set_to_none=True)
        losses.append((kl_loss.item(), lm_loss.item(), float(hid_loss.detach())))

        if step % args.log_every == 0:
            dt = time.time() - t0
            recent = losses[-args.log_every:]
            akl = np.mean([x[0] for x in recent]); alm = np.mean([x[1] for x in recent])
            ahid = np.mean([x[2] if len(x) > 2 else 0.0 for x in recent])  # old ckpts stored 2-tuples
            print(f"[step {step:6d}] kl {akl:.4f} | lm {alm:.4f} | hid {ahid:.4f} | lr {lr_at(step):.2e} "
                  f"| {tok_count/max(dt,1e-9):.0f} tok/s | ep {tok_count/max(tok_per_epoch,1):.1f} "
                  f"| peak {torch.cuda.max_memory_allocated(args.dev)/1e9:.1f}GB | {dt:.0f}s", flush=True)

        if step > start_step and step % args.save_every == 0:
            save(step)
            print(f"[full] checkpoint @ step {step} -> {args.ckpt}", flush=True)

        if step > start_step and step % args.gen_every == 0:
            model.eval()
            n_ok, n_scored = 0, 0
            for item in EVAL_PROMPTS:
                try:
                    s = quick_sample(model, tok, args.dev, item["q"], tools=item.get("tools"))
                    ok = eval_score(item, s)
                    if ok is not None:
                        n_scored += 1; n_ok += int(ok)
                    tag = "" if ok is None else (" [OK]" if ok else " [X]")
                    print(f"  [gen@{step} {item['cat']}]{tag} {item['q'][:60]!r} -> {repr(s[:140])}", flush=True)
                except Exception as e:
                    print(f"  [gen@{step} {item['cat']}] sample failed: {e}", flush=True)
            print(f"  [gen@{step}] scored {n_ok}/{n_scored}", flush=True)
            model.train()

        step += 1

    save(step)
    dt = time.time() - t0
    print(f"\n[full] STOPPED at step {step} | {tok_count} tok total | checkpoint saved -> {args.ckpt}", flush=True)
    print(f"[full] resume with: CUDA_VISIBLE_DEVICES=2 python full_train.py --resume", flush=True)


if __name__ == "__main__":
    main()
