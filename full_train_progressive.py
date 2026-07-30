"""Full, RESUMABLE progressive ternary-QAT training for Qwen3-1.7B (single GPU).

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
    CUDA_VISIBLE_DEVICES=2 python full_train_progressive.py --resume
"""
import argparse, os, sys, time, signal, math
import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, "/home/green-gpu/bonsai-pilot")
from ternary_qat import convert_to_progressive_ternary, freeze_non_ternary, set_progressive_alpha
import binary_qat as bq
from eval_probe import PROMPTS as EVAL_PROMPTS, score as eval_score

MODEL = os.environ.get("BQT_MODEL", "/home/green-gpu/bonsai-pilot/models/qwen3-orig")


def atomic_save(obj, path):
    tmp = path + ".tmp"
    torch.save(obj, tmp)
    os.replace(tmp, path)  # atomic on same fs -> checkpoint never half-written


def load_cache(path):
    if os.path.isdir(path):
        ids = np.load(os.path.join(path, "ids.npy"), mmap_mode="r")
        att = np.load(os.path.join(path, "att.npy"), mmap_mode="r")
        idx = np.load(os.path.join(path, "idx.npy"), mmap_mode="r")
        val = np.load(os.path.join(path, "val.npy"), mmap_mode="r")
        meta = np.load(os.path.join(path, "meta.npy"))
        print(f"[full-progressive] mmap cache dir {path}", flush=True)
        return ids, att, idx, val, meta
    z = np.load(path)
    print(f"[full-progressive] npz cache {path} (will materialize arrays; prefer extracted .npy dir)", flush=True)
    return z["ids"], z["att"], z["idx"], z["val"], z["meta"]


class CacheSet:
    """One or more teacher caches addressed by a single global sequence index.

    Corpus v6 (science/academic/general, added after the 20M pilot showed training only
    repairs covered domains) is cached separately rather than by rebuilding the 39 GB
    v5 cache. The shards stay memory-mapped and are never concatenated -- materialising
    them would cost 50+ GB of RAM -- so a batch gathers per shard and stitches the small
    per-batch slices together.
    """

    def __init__(self, paths):
        self.shards, self.sizes, names = [], [], []
        L = K = None
        for p in paths:
            ids, att, idx, val, meta = load_cache(p)
            n, l, k = (int(x) for x in meta)
            if L is None:
                L, K = l, k
            elif (l, k) != (L, K):
                raise SystemExit(f"cache {p} has (len,topk)=({l},{k}) but the first has "
                                 f"({L},{K}); rebuild it with matching --max-len/--topk")
            self.shards.append((ids, att, idx, val))
            self.sizes.append(n)
            names.append(f"{os.path.basename(p.rstrip('/'))}:{n:,}")
        self.L, self.K = L, K
        self.offsets = np.cumsum([0] + self.sizes)
        self.N = int(self.offsets[-1])
        self.tokens = sum(int(a.sum()) for _, a, _, _ in self.shards)
        print(f"[full] cache set: {' + '.join(names)} = {self.N:,} seqs, len {L}, top-{K} "
              f"| {self.tokens:,} real tok/epoch", flush=True)

    def gather(self, sel):
        """sel: global indices -> (ids, att, idx, val) numpy arrays for those rows."""
        sel = np.asarray(sel)
        shard_of = np.searchsorted(self.offsets, sel, side="right") - 1
        out = [None] * len(sel)
        for s in np.unique(shard_of):
            m = np.flatnonzero(shard_of == s)               # positions in the request
            local = sel[m] - self.offsets[s]
            order = np.argsort(local)                       # read ascending for mmap locality
            ids, att, idx, val = self.shards[s]
            take = local[order]
            got = (ids[take], att[take], idx[take], val[take])
            # row j of `got` is local[order[j]], which the caller asked for at m[order[j]]
            for j, o in enumerate(order):
                out[m[o]] = tuple(g[j] for g in got)
        return tuple(np.stack([o[c] for o in out]) for c in range(4))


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
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--cache", nargs="+",
                    default=["/home/green-gpu/bonsai-pilot/teacher_cache_v6.npz"],
                    help="one or more teacher caches; they are addressed as a single "
                         "index space and must share --max-len/--topk")
    ap.add_argument("--ckpt", default="/home/green-gpu/bonsai-pilot/progressive_train.ckpt")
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
    ap.add_argument("--progressive-tokens", type=int, default=500_000_000,
                    help="real token count where alpha reaches 1.0; alpha starts near FP and ends at hard ternary")
    ap.add_argument("--target-retention", type=float, default=0.50,
                    help="experiment target, logged for analysis only")
    ap.add_argument("--max-train-len", type=int, default=384,
                    help="trim each sequence to this many tokens during training; keeps progressive QAT inside 24GB")
    # ---- quantizer arm: ternary (the old run) or binary (Q1_0_g128, the 1-bit target) ----
    ap.add_argument("--quant", choices=("ternary", "binary"), default="ternary",
                    help="ternary = the original absmean {-1,0,+1} STE arm; "
                         "binary = tanh progressive binarization toward Q1_0_g128 (1.125 bpw)")
    ap.add_argument("--phases", type=int, default=bq.N_PHASES,
                    help="binary: number of smooth tanh phases before the hard quantizer")
    ap.add_argument("--hard-frac", type=float, default=0.15,
                    help="binary: fraction of --progressive-tokens spent AT the hard "
                         "quantizer, after the ramp finishes. The exported model is the "
                         "hard one, so this tail is not optional.")
    ap.add_argument("--train-embeddings", action="store_true", default=True,
                    help="binary: train the binarized tied embedding/LM head (required for "
                         "an end-to-end 1.125 bpw model)")
    ap.add_argument("--no-train-embeddings", dest="train_embeddings", action="store_false")
    ap.add_argument("--latent-dtype", default="float32", choices=("float32", "bfloat16"),
                    help="binary: dtype of the latent (shadow) weights")
    ap.add_argument("--split-layer", type=int, default=-1,
                    help="pipeline split across two GPUs: decoder layers [0,N) on --dev, "
                         "layers [N:) plus embed/norm/lm_head on --dev2. -1 = single GPU. "
                         "Binary QAT trains all 1.72B params with FP32 latents, which does "
                         "not fit one 24GB card.")
    ap.add_argument("--dev2", default="cuda:1")
    ap.add_argument("--grad-checkpointing", action="store_true",
                    help="recompute decoder-block activations in backward. Trades ~30%% "
                         "compute for a large activation saving, which is what limits "
                         "batch size on a single card.")
    ap.add_argument("--paged-optimizer", action="store_true",
                    help="keep AdamW8bit state in CPU memory (PagedAdamW8bit). Frees "
                         "~3.2 GB of VRAM, which is what lets full binary QAT run on ONE "
                         "24 GB card without freezing the embedding.")
    ap.add_argument("--binary-layers", default="all",
                    help="binary: 'all', or a comma list of decoder-layer indices to "
                         "binarize (diagnostic / curriculum knob)")
    ap.add_argument("--binary-embeddings", action="store_true", default=True)
    ap.add_argument("--no-binary-embeddings", dest="binary_embeddings", action="store_false",
                    help="leave embed/lm_head in BF16 (NOT a 1.125 bpw model; ablation only)")
    ap.add_argument("--exclude-idx", default=None,
                    help="npy of cache-row indices to NEVER train on. The frozen eval "
                         "splits were drawn from corpus_v5, so without this the "
                         "distribution_valid/test sequences are in the training stream -- "
                         "build it with `python -m slq_bridge.make_train_mask`.")
    ap.add_argument("--ramp", default="logt", choices=("phase", "logt"),
                    help="binary schedule pacing. 'phase' = linear in the phase index; "
                         "'logt' = geometric in temperature, which spends 37.6%% of the "
                         "run below the measured death threshold t=0.15 instead of 2.1%%")
    ap.add_argument("--snapshot-every", type=int, default=0,
                    help="also write <ckpt>.step<N> every N steps (~6.9 GB each) so a "
                         "collapse does not cost the whole run; 0 = rolling ckpt only")
    ap.add_argument("--hold-phase", type=float, default=-1.0,
                    help="binary: pin the schedule at this phase instead of ramping "
                         "(recovery diagnostics). Use --phases value for the hard quantizer.")
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(args.model)

    cache = CacheSet(args.cache if isinstance(args.cache, list) else [args.cache])
    N, L, K = cache.N, cache.L, cache.K
    tok_per_epoch = cache.tokens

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

    print(f"[full] loading + {args.quant}izing student on {args.dev} (teacher NOT loaded)", flush=True)
    if args.split_layer >= 0:
        # Layer-granular device_map: accelerate's align-device hooks sit on the decoder
        # layers, so swapping the leaf Linears inside them afterwards is safe -- the hook
        # has already put the layer's inputs on the right GPU. embed_tokens and the tied
        # lm_head must share a device (they share a Parameter), so both go on dev2 and the
        # logits are produced there.
        from transformers import AutoConfig
        nl = AutoConfig.from_pretrained(args.model).num_hidden_layers
        a, b = args.dev, args.dev2
        dmap = {"model.embed_tokens": b, "model.rotary_emb": a, "model.norm": b, "lm_head": b}
        dmap.update({f"model.layers.{i}": (a if i < args.split_layer else b) for i in range(nl)})
        print(f"[full] pipeline split at layer {args.split_layer}/{nl}: "
              f"{args.split_layer} layers on {a}, {nl-args.split_layer} + embed/head on {b}", flush=True)
        model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16,
                                                     device_map=dmap)
    else:
        model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16)
    if args.quant == "binary":
        # convert AFTER the device move: the latents are allocated straight on the GPU and
        # the shared Parameters (tied head, shared in_scales) never pass through _apply.
        if args.split_layer < 0:
            model = model.to(args.dev)
        only = None if args.binary_layers == "all" else {
            int(x) for x in args.binary_layers.split(",") if x.strip() != ""}
        model = bq.convert_to_progressive_binary(
            model, latent_dtype=getattr(torch, args.latent_dtype), n_phases=args.phases,
            only_layers=only, include_embeddings=args.binary_embeddings)
        bq.retie_shared(model, verbose=True)
        if only is not None:
            model = bq.freeze_to_binary_only(model)
        else:
            model = bq.freeze_non_binary(model, train_embeddings=args.train_embeddings)
        acc = bq.binary_accounting(model)
        print(f"[full-binary] target {acc['quantized_bpp']:.3f} bpw quantized / "
              f"{acc['whole_model_bpp']:.4f} bpw whole model | {acc['bytes']/1e6:.1f} MB | "
              f"{100*acc['binarized_params']/acc['total_params']:.3f}% of params binarized", flush=True)
    else:
        model = convert_to_progressive_ternary(model)
        model = freeze_non_ternary(model)
        if args.split_layer < 0:
            model = model.to(args.dev)
    model.train()
    model.config.use_cache = False
    if args.grad_checkpointing:
        model.gradient_checkpointing_enable()
        model.config.use_cache = False
        print("[full] gradient checkpointing ON", flush=True)

    # Paged optimizer state lives in CPU memory and is faulted in per step. Binary QAT
    # keeps all 1.72B params trainable with FP32 latents: 6.41 GB latents + 6.41 GB grads
    # + 3.20 GB AdamW8bit state = 16.02 GB, and the measured peak with activations was
    # 22.3 GB -- which OOM'd a 24 GB card on a 1.16 GB allocation. Paging the 3.20 GB of
    # optimizer state off-GPU covers that shortfall without freezing the embedding, so the
    # model stays end-to-end 1.125 bpw on a single card.
    from bitsandbytes.optim import AdamW8bit, PagedAdamW8bit
    params = [p for p in model.parameters() if p.requires_grad]
    OptCls = PagedAdamW8bit if args.paged_optimizer else AdamW8bit
    opt = OptCls(params, lr=args.lr, weight_decay=args.weight_decay, betas=(0.9, 0.95))
    print(f"[full] optimizer {OptCls.__name__} over {sum(p.numel() for p in params)/1e6:.1f}M "
          f"trainable params", flush=True)

    # the cache set gathers per shard; nothing is concatenated in memory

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
    print(f"[full-progressive] target_retention = {args.target_retention:.2%}", flush=True)
    print(f"[full-progressive] progressive_tokens = {args.progressive_tokens:,}", flush=True)
    print(f"[full] weight_decay = {args.weight_decay} (sparsity pressure)", flush=True)

    if args.hidden_prefix and args.bs != 1:
        raise SystemExit("hidden-state distillation currently supports --bs 1 only "
                         "(ragged per-example hidden slices); use --bs 1")
    if args.hidden_prefix and args.split_layer >= 0:
        raise SystemExit("hidden-state distillation assumes every hidden state is on one "
                         "device; not supported together with --split-layer")

    # schedule anchor: default to the step we (re)start at, so warmup happens at the
    # start of THIS phase; pass an explicit --sched-start so supervisor auto-resumes
    # don't restart warmup on every relaunch.
    sched_start = args.sched_start if args.sched_start >= 0 else start_step
    print(f"[full] lr schedule: peak {args.lr} warmup {args.warmup_steps} -> cosine to {args.min_lr} "
          f"| sched_start {sched_start} sched_total {args.sched_total} | grad_accum {args.grad_accum}", flush=True)

    # pool of cache rows we are allowed to train on. The frozen eval splits were drawn
    # from corpus_v5, so without the exclusion list distribution_valid/test sequences sit
    # in the training stream and the covered domains score partly on memorisation.
    pool = np.arange(N)
    if args.exclude_idx:
        excl = np.load(args.exclude_idx)
        pool = np.setdiff1d(pool, excl, assume_unique=True)
        print(f"[full] eval-split exclusion: {len(excl):,} rows dropped, "
              f"{len(pool):,}/{N:,} trainable ({100*len(pool)/N:.2f}%)", flush=True)
    else:
        print(f"[full] WARNING: no --exclude-idx; training on all {N:,} rows INCLUDING the "
              f"frozen eval splits", flush=True)
    P = len(pool)

    order = pool[rng.permutation(P)]
    ptr = 0
    def next_batch():
        nonlocal ptr, order
        if ptr + args.bs > P:
            order = pool[rng.permutation(P)]; ptr = 0
        sel = order[ptr:ptr + args.bs]; ptr += args.bs
        n_ids, n_att, n_idx, n_val = cache.gather(sel)
        # keep idx (int32) and val (float16) native until the trimmed slice below --
        # up-converting the whole cache would double/quadruple RAM
        b_ids = torch.from_numpy(n_ids.astype(np.int64))
        b_att = torch.from_numpy(n_att.astype(bool))
        b_idx = torch.from_numpy(n_idx)
        b_val = torch.from_numpy(n_val)
        # trim to this batch's real max length -- cache pads every seq to the
        # global L (576), but most examples are far shorter (mean ~280); training
        # at the fixed 576 for every step wastes memory/compute on pure padding.
        m = min(int(b_att.sum(dim=1).max().item()), args.max_train_len)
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
        progress = min(max(tok_count / max(args.progressive_tokens, 1), 0.0), 1.0)
        if args.quant == "binary":
            # phase index c in [0, phases]; t(0)=0 makes phase 0 the untouched FP model,
            # c == phases is the hard Q1_0_g128 quantizer.
            alpha = (args.hold_phase if args.hold_phase >= 0 else
                     bq.RAMPS[args.ramp](progress, n_phases=args.phases,
                                         hard_frac=args.hard_frac))
            bq.set_progressive_phase(model, alpha)
        else:
            alpha = progress
            set_progressive_alpha(model, alpha)

        out = model(ids, attention_mask=att, output_hidden_states=use_hidden)
        slogits = out.logits.float()
        # under a pipeline split the logits land on dev2; keep the loss where they are so
        # the [B,L,151936] tensor never crosses the bus
        ld = slogits.device
        if ld != ids.device:
            ids, att, idx, tlogp, attf = (ids.to(ld), att.to(ld), idx.to(ld),
                                          tlogp.to(ld), attf.to(ld))

        # KL over teacher top-K (positions predict next token; no shift, matches cache)
        # Avoid materializing full-vocab log_softmax. We only need teacher top-K
        # student log-probs: log p(k) = logit(k) - logsumexp(all logits).
        slogits_k = torch.gather(slogits, -1, idx)
        slogp_k = slogits_k - torch.logsumexp(slogits, dim=-1, keepdim=True)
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
            if args.quant == "binary":
                sched = (f"phase {alpha:5.2f}/{args.phases} t {bq.phase_temperature(alpha, args.phases):7.3f}"
                         + ("*HARD" if alpha >= args.phases else "     "))
            else:
                sched = f"alpha {alpha:.4f}"
            print(f"[step {step:6d}] kl {akl:.4f} | lm {alm:.4f} | hid {ahid:.4f} | {sched} | lr {lr_at(step):.2e} "
                  f"| {tok_count/max(dt,1e-9):.0f} tok/s | ep {tok_count/max(tok_per_epoch,1):.1f} "
                  f"| peak {torch.cuda.max_memory_allocated(args.dev)/1e9:.1f}GB | {dt:.0f}s", flush=True)

        if step > start_step and step % args.save_every == 0:
            save(step)
            print(f"[full] checkpoint @ step {step} -> {args.ckpt}", flush=True)
            if args.snapshot_every and step % args.snapshot_every == 0:
                snap = f"{args.ckpt}.step{step}"
                atomic_save({"model": {n: p.detach().cpu()
                                       for n, p in model.named_parameters() if p.requires_grad},
                             "step": step, "tok_count": tok_count, "phase": alpha}, snap)
                print(f"[full] snapshot -> {snap}", flush=True)
            if args.quant == "binary":
                # sampled (first 8 modules) -- the full sweep re-binarizes 1.7B weights
                st = bq.binary_stats(model, max_modules=8)
                print(f"[full-binary] dist_to_hard {st['dist_to_hard']:.4f} | "
                      f"row_scale {st['row_scale_mean']:.4f} | in_scale {st['in_scale_mean']:.4f}",
                      flush=True)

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
    print(f"[full] resume with: CUDA_VISIBLE_DEVICES=2 python full_train_progressive.py --resume", flush=True)


if __name__ == "__main__":
    main()
