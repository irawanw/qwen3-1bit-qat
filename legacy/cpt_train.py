"""Continued pre-training (LM objective) of the ternary Qwen3-1.7B.

No teacher. Plain next-token cross-entropy on general text (wikitext-103), with
ternary weights active (QAT/STE). Goal: get the ternary model to produce COHERENT
text again -- fix the repetition-loop degeneration before any task distillation.
Generates a sample every --gen-every steps so coherence can be watched live.
"""
import json, time, argparse, sys
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, "/home/green-gpu/bonsai-pilot")
from ternary_qat import convert_to_ternary, freeze_non_ternary, absmean_ternary

MODEL = "/home/green-gpu/bonsai-reveng/models/qwen3-orig"


def build_packed(tok, path, max_len, n_seq):
    """Concatenate paragraphs and slice into fixed-length LM blocks."""
    buf = []
    seqs = []
    for line in open(path):
        t = json.loads(line)["text"]
        ids = tok(t + "\n", add_special_tokens=False).input_ids
        buf.extend(ids)
        while len(buf) >= max_len:
            seqs.append(buf[:max_len])
            buf = buf[max_len:]
            if len(seqs) >= n_seq:
                return seqs
    return seqs


@torch.no_grad()
def sample(model, tok, dev, prompt, max_new=80):
    enc = tok.apply_chat_template([{"role": "user", "content": prompt}], add_generation_prompt=True,
                                  enable_thinking=False, return_tensors="pt", return_dict=True)
    ids = enc["input_ids"].to(dev)
    out = model.generate(ids, max_new_tokens=max_new, do_sample=False, pad_token_id=tok.eos_token_id,
                         attention_mask=enc["attention_mask"].to(dev))
    return tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--bs", type=int, default=4)
    ap.add_argument("--max-len", type=int, default=512)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--dev", default="cuda:3")
    ap.add_argument("--gen-every", type=int, default=500)
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--save", default="/home/green-gpu/bonsai-pilot/cpt_ckpt.pt")
    ap.add_argument("--init", default="")  # optionally warm-start from a prior ckpt
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(MODEL)
    print("[cpt] loading + ternarizing student on", args.dev, flush=True)
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16)
    model = convert_to_ternary(model)
    model = freeze_non_ternary(model)
    if args.init:
        sd = torch.load(args.init, map_location="cpu"); own = dict(model.named_parameters())
        for k, v in sd.items():
            if k in own: own[k].data.copy_(v.to(own[k].dtype))
        print("[cpt] warm-started from", args.init)
    model = model.to(args.dev)
    model.config.use_cache = False

    params = [p for p in model.parameters() if p.requires_grad]
    from bitsandbytes.optim import AdamW8bit
    opt = AdamW8bit(params, lr=args.lr, weight_decay=0.0, betas=(0.9, 0.95))

    print("[cpt] packing corpus...", flush=True)
    seqs = build_packed(tok, "/home/green-gpu/bonsai-pilot/bench/cpt_text.jsonl", args.max_len, args.steps * args.bs + 10)
    print(f"[cpt] {len(seqs)} LM blocks of {args.max_len} tokens; starting {args.steps} steps bs={args.bs}", flush=True)

    def batch(i):
        rows = [seqs[(i * args.bs + j) % len(seqs)] for j in range(args.bs)]
        return torch.tensor(rows, dtype=torch.long)

    tok_count = 0
    t0 = time.time()
    model.train()
    print("\n[cpt] === coherence BEFORE training (step 0) ===")
    model.eval(); print("  >", repr(sample(model, tok, args.dev, "Tell me about the sun.")[:200])); model.train()

    for step in range(args.steps):
        ids = batch(step).to(args.dev)
        tok_count += ids.numel()
        out = model(ids, labels=ids)   # HF computes shifted causal-LM CE
        loss = out.loss
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()

        if step % args.log_every == 0 or step == args.steps - 1:
            dt = time.time() - t0
            print(f"[step {step:5d}] lm_loss {loss.item():.4f} | {tok_count/dt:6.0f} tok/s | "
                  f"peak {torch.cuda.max_memory_allocated(args.dev)/1e9:.1f}GB | {dt:.0f}s", flush=True)
        if step > 0 and step % args.gen_every == 0:
            model.eval()
            print(f"  [gen@{step}] > {repr(sample(model, tok, args.dev, 'Tell me about the sun.')[:200])}", flush=True)
            model.train()

    torch.save({n: p.detach().cpu() for n, p in model.named_parameters() if p.requires_grad}, args.save)
    print(f"\n[cpt DONE] {args.steps} steps, {tok_count} tok, saved -> {args.save}")
    model.eval()
    for q in ["Tell me about the sun.", "What is the capital of France?", "Write one sentence about dogs."]:
        print(f"\nQ: {q}\nA: {repr(sample(model, tok, args.dev, q)[:250])}", flush=True)


if __name__ == "__main__":
    main()
