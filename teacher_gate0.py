"""GROUNDING CHECK (Gate 0): measure the TEACHER's own GSM8K accuracy in both modes:
  - thinking OFF  (exactly what we distilled into the student for 48h)
  - thinking ON   (chain-of-thought — what we should have distilled)

This establishes the distillation CEILING and quantifies how much thinking-off crippled
the signal. No student, no training — just the teacher (FP16 Qwen3-1.7B).

Writes full transcripts for both modes so every answer is auditable.
"""
import json, argparse, time, sys, torch
sys.path.insert(0, "/home/green-gpu/bonsai-pilot")
import eval_bench as EB
from transformers import AutoTokenizer, AutoModelForCausalLM

ap = argparse.ArgumentParser()
ap.add_argument("--n", type=int, default=50)
ap.add_argument("--dev", default="cuda:0")
args = ap.parse_args()

tok = AutoTokenizer.from_pretrained(EB.MODEL)
print("[gate0] loading FP16 teacher...", flush=True)
model = AutoModelForCausalLM.from_pretrained(EB.MODEL, dtype=torch.float16).to(args.dev).eval()
for p in model.parameters():
    p.requires_grad_(False)

@torch.no_grad()
def ask(user, think, max_new):
    enc = tok.apply_chat_template(
        [{"role": "system", "content": EB.SYS}, {"role": "user", "content": user}],
        add_generation_prompt=True, enable_thinking=think,
        return_tensors="pt", return_dict=True)
    ids = enc["input_ids"].to(args.dev); am = enc["attention_mask"].to(args.dev)
    out = model.generate(ids, max_new_tokens=max_new, do_sample=False,
                         pad_token_id=tok.eos_token_id, attention_mask=am, use_cache=True)
    return tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True)

def run(think, tag, max_new):
    data = [json.loads(l) for l in open(f"{EB.BENCH}/gsm8k_test.jsonl")][:args.n]
    correct = 0; t0 = time.time()
    path = f"teacher_gsm8k_{tag}.txt"
    f = open(path, "w")
    f.write(f"TEACHER GSM8K — thinking={'ON' if think else 'OFF'} — {args.n} problems — FP16 Qwen3-1.7B\n"+"="*90+"\n")
    for i, ex in enumerate(data):
        q = ex["question"] + "\nSolve step by step and end with 'The answer is <number>.'"
        gen = ask(q, think, max_new)
        pred = EB.extract_num(gen); gold = EB.gsm8k_gold(ex["answer"])
        try: ok = pred is not None and abs(float(pred)-float(gold)) < 1e-4
        except ValueError: ok = (pred == gold)
        correct += ok
        f.write(f"\n----- #{i+1} [{'PASS' if ok else 'FAIL'}] pred={pred} gold={gold} -----\nQ: {ex['question'].strip()}\n\nTEACHER:\n{gen}\n"+"-"*90+"\n"); f.flush()
        if (i+1) % 5 == 0 or i == 0:
            dt = time.time()-t0
            print(f"[{tag} {i+1}/{args.n}] {correct}/{i+1}={correct/(i+1):.3f} | {dt/(i+1):.1f}s/ex", flush=True)
    acc = correct/len(data)
    f.write(f"\n{'='*90}\nRESULT thinking={'ON' if think else 'OFF'}: {correct}/{len(data)} = {acc:.4f}\n"); f.close()
    print(f"[TEACHER thinking={'ON' if think else 'OFF'}] {correct}/{len(data)} = {acc:.4f}  -> {path}", flush=True)
    return acc

print("="*70); print("MODE 1/2: thinking OFF (what we distilled)"); print("="*70)
off = run(False, "thinkOFF", 400)
print("="*70); print("MODE 2/2: thinking ON (chain-of-thought)"); print("="*70)
on = run(True, "thinkON", 1024)
print(f"\n===== GATE 0 RESULT =====\nteacher thinking OFF: {off:.3f}\nteacher thinking ON : {on:.3f}")
