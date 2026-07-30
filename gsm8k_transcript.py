"""Run GSM8K on the trained ternary student and write the FULL transcript of every
problem: question, the model's complete (untruncated) answer, the extracted number,
the gold answer, and PASS/FAIL. Reuses eval_bench's model loading + scoring so the
numbers match the benchmark exactly.

Usage: python3 gsm8k_transcript.py --ckpt full_train.ckpt --n 50 --dev cuda:0
Writes:  gsm8k_transcript_<step>.txt   (human-readable)
"""
import json, argparse, time, sys, torch
sys.path.insert(0, "/home/green-gpu/bonsai-pilot")
import eval_bench as EB
from transformers import AutoTokenizer

ap = argparse.ArgumentParser()
ap.add_argument("--ckpt", default="full_train.ckpt")
ap.add_argument("--n", type=int, default=50)
ap.add_argument("--dev", default="cuda:0")
ap.add_argument("--max-new", type=int, default=400)
args = ap.parse_args()

step = torch.load(args.ckpt, map_location="cpu").get("step", "?")
out_path = f"gsm8k_transcript_{step}.txt"

print(f"[gsm8k-transcript] loading student from {args.ckpt} (step {step})", flush=True)
tok = AutoTokenizer.from_pretrained(EB.MODEL)
model = EB.load_model("student", args.ckpt, args.dev)

data = [json.loads(l) for l in open(f"{EB.BENCH}/gsm8k_test.jsonl")][:args.n]
correct = 0
t0 = time.time()
f = open(out_path, "w")
f.write(f"GSM8K FULL TRANSCRIPT — student ckpt step {step} — {args.n} held-out test problems\n")
f.write(f"format: system-prompt + chat-template (enable_thinking=False), greedy decode, max_new={args.max_new}\n")
f.write("="*90 + "\n")

for i, ex in enumerate(data):
    q = ex["question"] + "\nSolve step by step and end with 'The answer is <number>.'"
    gen = EB.chat(model, tok, q, args.dev, max_new=args.max_new)
    pred = EB.extract_num(gen)
    gold = EB.gsm8k_gold(ex["answer"])
    try:
        ok = pred is not None and abs(float(pred) - float(gold)) < 1e-4
    except ValueError:
        ok = (pred == gold)
    correct += ok
    block = (
        f"\n----- #{i+1}  [{'PASS' if ok else 'FAIL'}]  pred={pred}  gold={gold} -----\n"
        f"Q: {ex['question'].strip()}\n\n"
        f"MODEL ANSWER (full):\n{gen}\n"
        + "-"*90 + "\n"
    )
    f.write(block); f.flush()
    dt = time.time() - t0
    print(f"[{i+1}/{args.n}] {'PASS' if ok else 'FAIL'} pred={pred} gold={gold} "
          f"| running {correct}/{i+1}={correct/(i+1):.3f} | {dt/(i+1):.1f}s/ex", flush=True)

acc = correct / len(data)
f.write(f"\n{'='*90}\nRESULT: {correct}/{len(data)} = {acc:.4f}\n")
f.close()
print(f"\n[GSM8K] {correct}/{len(data)} = {acc:.4f}")
print(f"[gsm8k-transcript] full transcript written -> {out_path}", flush=True)
