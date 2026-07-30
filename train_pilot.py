"""Ternary QAT distillation pilot: Qwen3-1.7B FP16 teacher -> ternary student.

Teacher (frozen FP16) on cuda:0 supplies target logits.
Student (ternary QAT, STE) on cuda:3 trains to match them via KL.
This is a PILOT: it runs a fixed small number of steps to MEASURE
tokens/sec, memory, and the loss slope before any long commitment.
"""
import json, time, math, argparse, sys
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, "/home/green-gpu/bonsai-pilot")
from ternary_qat import convert_to_ternary, freeze_non_ternary, absmean_ternary

MODEL = "/home/green-gpu/bonsai-reveng/models/qwen3-orig"
TOK = "/home/green-gpu/bonsai-reveng/models/qwen3-orig"  # bonsai-unpacked tokenizer is broken (0 tokens)


def load_corpus(path, tok, max_len, dev, limit=None):
    texts = [json.loads(l)["text"] for l in open(path)]
    if limit:
        texts = texts[:limit]
    batches = []
    for t in texts:
        ids = tok(t, return_tensors="pt", truncation=True, max_length=max_len).input_ids
        batches.append(ids)
    return batches


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--bs", type=int, default=2)
    ap.add_argument("--max-len", type=int, default=512)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--temp", type=float, default=1.0)
    ap.add_argument("--teacher-dev", default="cuda:0")
    ap.add_argument("--student-dev", default="cuda:3")
    ap.add_argument("--log-every", type=int, default=10)
    ap.add_argument("--corpus", default="/home/green-gpu/bonsai-pilot/corpus.jsonl")
    ap.add_argument("--save", default="")
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(TOK)
    print("[pilot] loading teacher (FP16) on", args.teacher_dev)
    teacher = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.float16).to(args.teacher_dev).eval()
    for p in teacher.parameters():
        p.requires_grad_(False)

    print("[pilot] loading student (bf16) on", args.student_dev)
    student = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.bfloat16).to(args.student_dev)
    student = convert_to_ternary(student)
    student = freeze_non_ternary(student).to(args.student_dev)
    student.train()
    student.config.use_cache = False

    params = [p for p in student.parameters() if p.requires_grad]
    try:
        from bitsandbytes.optim import AdamW8bit
        opt = AdamW8bit(params, lr=args.lr, weight_decay=0.0, betas=(0.9, 0.95))
        print("[pilot] optimizer: bitsandbytes AdamW8bit (8-bit states)")
    except Exception as e:
        opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0, betas=(0.9, 0.95))
        print("[pilot] optimizer: torch AdamW (bnb unavailable:", repr(e)[:60], ")")

    corpus = load_corpus(args.corpus, tok, args.max_len, "cpu")
    print(f"[pilot] corpus {len(corpus)} seqs; starting {args.steps} steps bs={args.bs} maxlen={args.max_len}")

    def get_batch(i):
        seqs = [corpus[(i * args.bs + j) % len(corpus)].squeeze(0) for j in range(args.bs)]
        m = max(s.numel() for s in seqs)
        pad = tok.pad_token_id or tok.eos_token_id
        out = torch.full((len(seqs), m), pad, dtype=torch.long)
        att = torch.zeros((len(seqs), m), dtype=torch.long)
        for k, s in enumerate(seqs):
            out[k, :s.numel()] = s
            att[k, :s.numel()] = 1
        return out, att

    losses = []
    tok_count = 0
    t0 = time.time()
    for step in range(args.steps):
        ids, att = get_batch(step)
        n_tok = int(att.sum().item())
        tok_count += n_tok

        with torch.no_grad():
            tl = teacher(ids.to(args.teacher_dev), attention_mask=att.to(args.teacher_dev)).logits
            tl = tl.to(args.student_dev)

        sl = student(ids.to(args.student_dev), attention_mask=att.to(args.student_dev)).logits

        T = args.temp
        mask = att.to(args.student_dev).bool().unsqueeze(-1)
        # KL(teacher || student) over the vocab, temperature-scaled, masked to real tokens.
        # Compute in fp32: bf16 log_softmax underflows to -inf on the 152k vocab, and
        # p_teacher * (-inf) => 0*inf => NaN. fp32 keeps every term finite.
        logp_s = F.log_softmax(sl.float() / T, dim=-1)
        logp_t = F.log_softmax(tl.float() / T, dim=-1)
        p_t = logp_t.exp()
        kl = (p_t * (logp_t - logp_s)).sum(-1, keepdim=True)
        loss = (kl * mask).sum() / mask.sum().clamp_min(1) * (T * T)

        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()

        losses.append(loss.item())
        if step % args.log_every == 0 or step == args.steps - 1:
            dt = time.time() - t0
            tps = tok_count / dt
            mem = torch.cuda.max_memory_allocated(args.student_dev) / 1e9
            recent = sum(losses[-args.log_every:]) / min(len(losses), args.log_every)
            print(f"[step {step:4d}] loss {loss.item():.4f} (avg{args.log_every} {recent:.4f}) "
                  f"| {tps:6.0f} tok/s | student peak {mem:.1f}GB | elapsed {dt:.0f}s", flush=True)

    dt = time.time() - t0
    print(f"\n[pilot DONE] {args.steps} steps in {dt:.0f}s | {tok_count} tok | {tok_count/dt:.0f} tok/s")
    print(f"[pilot] loss first10 {sum(losses[:10])/10:.4f} -> last10 {sum(losses[-10:])/10:.4f}")
    # ternary sparsity sanity
    for name, mod in student.named_modules():
        if hasattr(mod, "ternary_stats"):
            print(f"[pilot] sample sparsity {name}: {mod.ternary_stats()}")
            break
    if args.save:
        torch.save({n: p.detach().cpu() for n, p in student.named_parameters() if p.requires_grad}, args.save)
        print("[pilot] saved trainable params ->", args.save)


if __name__ == "__main__":
    main()
