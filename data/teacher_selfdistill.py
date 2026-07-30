"""Phase 0 (self-distillation): let the FP16 Qwen3-1.7B teacher generate its OWN
answers to the diverse prompts_v5.jsonl pool (code/reasoning/tools/chat-QA). This
fixes the v4 corpus problem two ways at once:
  1. Diversity -- 4 balanced categories instead of 96% arithmetic/GSM8K.
  2. Teacher/corpus consistency -- since the teacher wrote the answer, the KL
     distillation target and the ground-truth text can never disagree (this is
     exactly the class of bug that caused the earlier <think>-spam collapse).

Uses tok.apply_chat_template(..., enable_thinking=False) directly (not a hand-
rolled prefix string) for every example, INCLUDING tool-calling ones (tools=...
auto-injects the <tools>...</tools> system block) -- this guarantees the corpus
text is byte-for-byte what the teacher was actually conditioned on.

Resumable: progress index written only after a full batch is generated AND
appended to corpus_v5.jsonl, so a crash mid-batch just redoes that batch (no
partial/corrupt lines). SIGINT/SIGTERM stop cleanly after the in-flight batch.
"""
import argparse, json, os, signal, sys, time
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

# the bonsai-reveng checkout this originally pointed at no longer exists; the teacher
# lives in this repo now. Overridable so a run records which weights wrote the corpus.
MODEL = os.environ.get("BQT_MODEL", "/home/green-gpu/bonsai-pilot/models/qwen3-orig")
SYS = "You are a helpful, precise assistant."


def build_prompt_text(tok, item):
    messages = [{"role": "system", "content": SYS}, {"role": "user", "content": item["q"]}]
    return tok.apply_chat_template(messages, tools=item["tools"], tokenize=False,
                                    add_generation_prompt=True, enable_thinking=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--prompts", default="/home/green-gpu/bonsai-pilot/prompts_v5.jsonl")
    ap.add_argument("--out", default="/home/green-gpu/bonsai-pilot/corpus_v5.jsonl")
    ap.add_argument("--progress", default="/home/green-gpu/bonsai-pilot/selfdistill_progress.txt")
    ap.add_argument("--dev", default="cuda:0")
    ap.add_argument("--bs", type=int, default=192)
    ap.add_argument("--max-new", type=int, default=320)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--top-p", type=float, default=0.9)
    ap.add_argument("--budget-sec", type=int, default=21600)  # 6h
    args = ap.parse_args()

    prompts = [json.loads(l) for l in open(args.prompts)]
    print(f"[selfdistill] {len(prompts)} prompts loaded", flush=True)

    start_idx = 0
    if os.path.exists(args.progress):
        start_idx = int(open(args.progress).read().strip() or 0)
        print(f"[selfdistill] RESUMING from index {start_idx}", flush=True)

    tok = AutoTokenizer.from_pretrained(args.model)
    tok.padding_side = "left"
    print("[selfdistill] loading FP16 teacher...", flush=True)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16).to(args.dev)
    model.eval()
    im_end = tok.convert_tokens_to_ids("<|im_end|>")

    stop = {"flag": False}
    def on_sig(signum, frame):
        print(f"\n[selfdistill] signal {signum} -> will stop after current batch", flush=True)
        stop["flag"] = True
    signal.signal(signal.SIGINT, on_sig)
    signal.signal(signal.SIGTERM, on_sig)

    t0 = time.time()
    idx = start_idx
    n = len(prompts)
    gen_tok_total = 0
    cat_counts = {}
    out_f = open(args.out, "a")
    while idx < n and not stop["flag"] and (time.time() - t0) < args.budget_sec:
        batch_items = prompts[idx: idx + args.bs]
        texts = [build_prompt_text(tok, it) for it in batch_items]
        enc = tok(texts, return_tensors="pt", padding=True, add_special_tokens=False).to(args.dev)
        with torch.no_grad():
            out = model.generate(**enc, max_new_tokens=args.max_new, do_sample=True,
                                  temperature=args.temperature, top_p=args.top_p,
                                  pad_token_id=tok.eos_token_id, eos_token_id=im_end)
        plen = enc["input_ids"].shape[1]
        lines = []
        for i, it in enumerate(batch_items):
            new_ids = out[i, plen:]
            nz = (new_ids == im_end).nonzero()
            cut = nz[0].item() if len(nz) else new_ids.shape[0]
            ans = tok.decode(new_ids[:cut], skip_special_tokens=False)
            gen_tok_total += cut
            full_text = texts[i] + ans + "<|im_end|>\n"
            lines.append(json.dumps({"text": full_text, "cat": it["cat"]}))
            cat_counts[it["cat"]] = cat_counts.get(it["cat"], 0) + 1
        out_f.write("\n".join(lines) + "\n")
        out_f.flush()
        idx += len(batch_items)
        with open(args.progress + ".tmp", "w") as pf:
            pf.write(str(idx))
        os.replace(args.progress + ".tmp", args.progress)

        dt = time.time() - t0
        print(f"[selfdistill] idx {idx}/{n} | batch {len(batch_items)} | "
              f"{gen_tok_total/max(dt,1e-9):.0f} tok/s | {dt:.0f}s | cats={cat_counts}", flush=True)

    out_f.close()
    reason = "prompt pool exhausted" if idx >= n else ("time budget reached" if not stop["flag"] else "signal received")
    print(f"\n[selfdistill] STOPPED at idx {idx}/{n} ({reason}) | {gen_tok_total} tok generated | "
          f"{args.out}", flush=True)


if __name__ == "__main__":
    main()
