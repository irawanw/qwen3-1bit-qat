"""Held-out benchmark eval: GSM8K (exact-match) + HumanEval (code-execution pass@1).

Model-agnostic. Loads one of:
  --mode teacher         : FP16 Qwen3-1.7B (the ceiling)
  --mode rtn             : ternary student, NO training (absmean-g128 RTN floor)
  --mode student --ckpt  : ternary student with trained params loaded (QAT result)

Reports raw accuracy; compare student/teacher for retention.
Greedy decoding. HumanEval runs generated code in a subprocess with a timeout.
"""
import json, re, argparse, sys, os, tempfile, subprocess, signal, textwrap
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, "/home/green-gpu/bonsai-pilot")
from ternary_qat import convert_to_ternary, freeze_non_ternary, absmean_ternary, bake_for_inference

MODEL = "/home/green-gpu/bonsai-reveng/models/qwen3-orig"
BENCH = "/home/green-gpu/bonsai-pilot/bench"


def load_model(mode, ckpt, dev):
    dt = torch.float16 if mode == "teacher" else torch.bfloat16
    m = AutoModelForCausalLM.from_pretrained(MODEL, dtype=dt).to(dev).eval()
    if mode in ("rtn", "student"):
        m = convert_to_ternary(m, verbose=False)
        m = freeze_non_ternary(m)
        if mode == "student":
            sd = torch.load(ckpt, map_location="cpu")
            if isinstance(sd, dict) and "model" in sd:   # full_train.ckpt wraps params under "model"
                sd = sd["model"]
            own = dict(m.named_parameters())
            n = 0
            for k, v in sd.items():
                if k in own:
                    own[k].data.copy_(v.to(own[k].dtype))
                    n += 1
            print(f"[eval] loaded {n}/{len(sd)} trained params from {ckpt}")
        m = bake_for_inference(m, dtype=torch.bfloat16).to(dev).eval()
    for p in m.parameters():
        p.requires_grad_(False)
    return m


SYS = "You are a helpful, precise assistant."  # the ternary student was TRAINED with this
                                               # system prompt and collapses to garbage without it

@torch.no_grad()
def chat(model, tok, user, dev, max_new=320):
    enc = tok.apply_chat_template([{"role": "system", "content": SYS},
                                   {"role": "user", "content": user}],
                                  add_generation_prompt=True, enable_thinking=False,
                                  return_tensors="pt", return_dict=True)
    ids = enc["input_ids"].to(dev)
    am = enc["attention_mask"].to(dev)
    out = model.generate(ids, max_new_tokens=max_new, do_sample=False,
                         pad_token_id=tok.eos_token_id, attention_mask=am, use_cache=True)
    return tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True)


# ---------------- GSM8K ----------------
def gsm8k_gold(ans):
    return ans.split("####")[-1].strip().replace(",", "")

def extract_num(text):
    # prefer the number following "answer is"; else the last number in the text
    m = re.findall(r"answer is[^\d\-]*(-?\d[\d,]*\.?\d*)", text, re.IGNORECASE)
    cand = m[-1] if m else None
    if cand is None:
        nums = re.findall(r"-?\d[\d,]*\.?\d*", text.replace(",", ""))
        cand = nums[-1] if nums else None
    return cand.replace(",", "").rstrip(".") if cand else None

def eval_gsm8k(model, tok, dev, n):
    import time
    data = [json.loads(l) for l in open(f"{BENCH}/gsm8k_test.jsonl")][:n]
    correct = 0
    t0 = time.time()
    for i, ex in enumerate(data):
        gen = chat(model, tok, ex["question"] + "\nSolve step by step and end with 'The answer is <number>.'", dev, max_new=320)
        pred = extract_num(gen)
        gold = gsm8k_gold(ex["answer"])
        try:
            ok = pred is not None and abs(float(pred) - float(gold)) < 1e-4
        except ValueError:
            ok = (pred == gold)
        correct += ok
        if (i + 1) % 5 == 0 or i == 0:
            dt = time.time() - t0
            print(f"[gsm8k {i+1}/{len(data)}] running {correct}/{i+1}={correct/(i+1):.3f} "
                  f"| {dt/(i+1):.1f}s/ex | eta {dt/(i+1)*(len(data)-i-1):.0f}s", flush=True)
    acc = correct / len(data)
    print(f"[GSM8K] {correct}/{len(data)} = {acc:.3f}")
    return acc


# ---------------- HumanEval ----------------
def run_code(program, timeout=8):
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as f:
        f.write(program)
        path = f.name
    try:
        r = subprocess.run([sys.executable, path], capture_output=True,
                           timeout=timeout, text=True)
        ok = r.returncode == 0
    except subprocess.TimeoutExpired:
        ok = False
    except Exception:
        ok = False
    finally:
        os.unlink(path)
    return ok

def extract_code(text, entry_point):
    # 1) a properly-closed ```python block
    m = re.search(r"```(?:python)?\n(.*?)```", text, re.DOTALL)
    if m:
        return m.group(1)
    # 2) truncated: opening fence but generation was cut before the closing fence
    m = re.search(r"```(?:python)?\n(.*)$", text, re.DOTALL)
    if m:
        return m.group(1)
    # 3) no fence at all: keep only from the first def/import onward, dropping prose preamble
    m = re.search(r"(?m)^(?:from |import |def |class ).*", text)
    return text[m.start():] if m else text

def eval_humaneval(model, tok, dev, n):
    import time
    data = [json.loads(l) for l in open(f"{BENCH}/humaneval.jsonl")][:n]
    passed = 0
    t0 = time.time()
    for i, ex in enumerate(data):
        gen = chat(model, tok, "Complete this Python function. Return the full function in a "
                   "```python code block.\n\n" + ex["prompt"], dev, max_new=640)
        code = extract_code(gen, ex["entry_point"])
        # ensure the entry point is defined; run against the official tests
        program = code + "\n" + ex["test"] + f"\ncheck({ex['entry_point']})\n"
        ok = run_code(program)
        passed += ok
        if (i + 1) % 5 == 0 or i == 0:
            dt = time.time() - t0
            print(f"[he {i+1}/{len(data)}] running {passed}/{i+1}={passed/(i+1):.3f} "
                  f"| {dt/(i+1):.1f}s/ex", flush=True)
    acc = passed / len(data)
    print(f"[HumanEval] {passed}/{len(data)} = {acc:.3f}")
    return acc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=["teacher", "rtn", "student"])
    ap.add_argument("--ckpt", default="")
    ap.add_argument("--dev", default="cuda:3")
    ap.add_argument("--gsm8k", type=int, default=200)
    ap.add_argument("--humaneval", type=int, default=40)
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(MODEL)
    model = load_model(args.mode, args.ckpt, args.dev)
    print(f"=== EVAL mode={args.mode} gsm8k_n={args.gsm8k} he_n={args.humaneval} ===", flush=True)
    g = eval_gsm8k(model, tok, args.dev, args.gsm8k) if args.gsm8k else None
    h = eval_humaneval(model, tok, args.dev, args.humaneval) if args.humaneval else None
    print(f"\n[RESULT] mode={args.mode} GSM8K={g} HumanEval={h}")


if __name__ == "__main__":
    main()
