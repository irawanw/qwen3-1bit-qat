"""Phase 1 of offline distillation: cache the teacher's top-K logits to disk.

Runs ONLY the FP16 teacher on one GPU, forwards the corpus, and saves per-token
top-K (indices + log-probs) so the student can be trained later with the teacher
NOT in memory -> single-GPU distillation. Full 152k-vocab dist would be 304KB/token;
top-K is ~300B/token, a ~1000x reduction that keeps essentially all the signal.

--hidden-layers (optional): ALSO dump per-token hidden states (block-output residual
stream) for the given 0-indexed decoder layers, so training can do dense per-layer
feature distillation (match ternary student's activations to the FP16 teacher's at
each layer). Stored RAGGED (real tokens only, no padding) and INT8 (per-token absmax
scale) to fit on disk -- ~46GB/layer for corpus_v5 vs 92GB fp16, and the padding-free
layout halves it again vs the [N,L] logit grid. These are MSE regression targets, so
~0.4% int8 error is irrelevant. Written as raw memmaps + a small offsets sidecar; the
teacher is still loaded exactly ONCE (same forward that makes the logit cache).
"""
import json, argparse, sys, time, os
import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL = os.environ.get("BQT_MODEL", "/home/green-gpu/bonsai-pilot/models/qwen3-orig")


class HiddenWriter:
    """Streams ragged int8-quantized hidden states for a set of layers to disk memmaps.
    Layout per layer L: <prefix>.L{L}.i8  = int8 [total_real, H]
                        <prefix>.L{L}.scale.f16 = float16 [total_real]  (per-token absmax/127)
    Sidecar <prefix>.meta.npz: offsets [N+1] int64, layers, H, total_real.
    Dequant at train time: h ~= q.float() * scale[:,None]."""

    def __init__(self, prefix, layers, H, total_real, n_seqs):
        self.prefix = prefix
        self.layers = list(layers)
        self.H = H
        self.total_real = total_real
        self.pos = 0
        self.offsets = np.zeros(n_seqs + 1, dtype=np.int64)
        self.seq_i = 0
        self.q = {L: np.lib.format.open_memmap(f"{prefix}.L{L}.i8", mode="w+",
                                               dtype=np.int8, shape=(total_real, H))
                  for L in self.layers}
        self.s = {L: np.lib.format.open_memmap(f"{prefix}.L{L}.scale.f16", mode="w+",
                                               dtype=np.float16, shape=(total_real,))
                  for L in self.layers}
        gb = len(self.layers) * total_real * (H + 2) / 1e9
        print(f"[cache] hidden writer: layers {self.layers}, total_real={total_real:,}, ~{gb:.0f}GB", flush=True)

    def add_example(self, hs_by_layer, n):
        """hs_by_layer: dict L -> float tensor [n, H] (real tokens only). Appends one seq."""
        self.offsets[self.seq_i] = self.pos
        for L in self.layers:
            h = hs_by_layer[L].float()                                  # [n,H]
            absmax = h.abs().amax(-1, keepdim=True).clamp_min(1e-8)     # [n,1]
            scale = absmax / 127.0
            q = torch.clamp(torch.round(h / scale), -127, 127).to(torch.int8)
            self.q[L][self.pos:self.pos + n] = q.cpu().numpy()
            self.s[L][self.pos:self.pos + n] = scale.squeeze(-1).half().cpu().numpy()
        self.pos += n
        self.seq_i += 1

    def close(self):
        self.offsets[self.seq_i] = self.pos
        for L in self.layers:
            self.q[L].flush(); self.s[L].flush()
        np.savez(f"{self.prefix}.meta.npz", offsets=self.offsets,
                 layers=np.array(self.layers, dtype=np.int64),
                 H=np.int64(self.H), total_real=np.int64(self.pos))
        print(f"[cache] hidden writer closed: wrote {self.pos:,} token-rows across {self.seq_i} seqs", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", default="/home/green-gpu/bonsai-pilot/corpus_v2.jsonl")
    ap.add_argument("--out", default="/home/green-gpu/bonsai-pilot/teacher_cache.npz")
    ap.add_argument("--max-len", type=int, default=256)
    ap.add_argument("--topk", type=int, default=50)
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--limit", type=int, default=3000)
    ap.add_argument("--dev", default="cuda:3")
    ap.add_argument("--hidden-layers", default="",
                    help="comma-sep 0-indexed decoder layers to also dump hidden states for, e.g. '6,13,20,27'")
    ap.add_argument("--hidden-prefix", default="/home/green-gpu/bonsai-pilot/teacher_hidden_v5",
                    help="path prefix for the hidden-state memmaps + meta sidecar")
    args = ap.parse_args()

    hlayers = [int(x) for x in args.hidden_layers.split(",") if x.strip() != ""]

    tok = AutoTokenizer.from_pretrained(MODEL)
    pad_id = tok.pad_token_id or tok.eos_token_id
    print(f"[cache] loading FP16 teacher on {args.dev}", flush=True)
    teacher = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float16).to(args.dev).eval()
    for p in teacher.parameters():
        p.requires_grad_(False)

    texts = [json.loads(l)["text"] for l in open(args.corpus)][:args.limit]
    seqs = [tok(t, truncation=True, max_length=args.max_len).input_ids for t in texts]
    N, L, K = len(seqs), args.max_len, args.topk
    print(f"[cache] {N} seqs, max_len {L}, top-{K}; ~{N*L*K*6/1e6:.0f}MB", flush=True)

    all_ids = np.full((N, L), pad_id, dtype=np.int32)
    all_att = np.zeros((N, L), dtype=np.uint8)
    all_idx = np.zeros((N, L, K), dtype=np.int32)
    all_val = np.zeros((N, L, K), dtype=np.float16)

    hwriter = None
    if hlayers:
        H = teacher.config.hidden_size
        total_real = int(sum(min(len(s), L) for s in seqs))
        hwriter = HiddenWriter(args.hidden_prefix, hlayers, H, total_real, N)

    t0 = time.time()
    for b in range(0, N, args.bs):
        chunk = seqs[b:b + args.bs]
        m = min(max(len(s) for s in chunk), L)
        ids = torch.full((len(chunk), m), pad_id, dtype=torch.long)
        att = torch.zeros((len(chunk), m), dtype=torch.long)
        for k, s in enumerate(chunk):
            ids[k, :len(s)] = torch.tensor(s[:m]); att[k, :len(s)] = 1
        with torch.no_grad():
            out = teacher(ids.to(args.dev), attention_mask=att.to(args.dev),
                          output_hidden_states=bool(hlayers))
            logits = out.logits.float()
            logp = F.log_softmax(logits, dim=-1)
            val, idx = logp.topk(K, dim=-1)             # [b, m, K]
        for k in range(len(chunk)):
            n = int(att[k].sum())
            all_ids[b + k, :m] = ids[k].numpy()
            all_att[b + k, :n] = 1
            all_idx[b + k, :m] = idx[k].cpu().numpy()
            all_val[b + k, :m] = val[k].cpu().numpy().astype(np.float16)
            if hwriter is not None:
                # out.hidden_states[j] = output of decoder layer j-1 (index 0 = embeddings),
                # so block-output of 0-indexed layer Lyr is hidden_states[Lyr+1]. Real tokens only.
                hs = {Lyr: out.hidden_states[Lyr + 1][k, :n] for Lyr in hlayers}
                hwriter.add_example(hs, n)
        if (b // args.bs) % 20 == 0:
            dt = time.time() - t0
            done = b + len(chunk)
            print(f"[cache {done}/{N}] {done/max(dt,1e-9):.0f} seq/s | eta {dt/max(done,1)*(N-done):.0f}s", flush=True)

    meta = np.array([N, L, K], dtype=np.int64)
    if args.out.endswith(".npz"):
        np.savez(args.out, ids=all_ids, att=all_att, idx=all_idx, val=all_val, meta=meta)
    else:
        # directory of .npy files: the trainer memory-maps these, and writing them directly
        # avoids materialising a second full copy during an npz extract step
        os.makedirs(args.out, exist_ok=True)
        for name, arr in (("ids", all_ids), ("att", all_att), ("idx", all_idx),
                          ("val", all_val), ("meta", meta)):
            np.save(os.path.join(args.out, name + ".npy"), arr)
    if hwriter is not None:
        hwriter.close()
    dt = time.time() - t0
    print(f"[cache DONE] {N} seqs in {dt:.0f}s -> {args.out}", flush=True)
    if os.path.isdir(args.out):
        tot = sum(os.path.getsize(os.path.join(args.out, f)) for f in os.listdir(args.out))
        print(f"[cache] dir size {tot/1e9:.2f} GB (memory-mappable .npy)")
    else:
        print(f"[cache] file size {os.path.getsize(args.out)/1e6:.0f} MB")


if __name__ == "__main__":
    main()
