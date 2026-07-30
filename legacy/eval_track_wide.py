"""Run the wider 49-prompt eval_probe_wide.py benchmark against the current
full_train.ckpt, score it, append to eval_track_wide_log.jsonl, print a
per-category scoreboard. Read-only w.r.t. training; loads on its own GPU
(default cuda:0) so it never touches the live training run.

Usage: CUDA_VISIBLE_DEVICES=2 python3 eval_track_wide.py
"""
import json, sys, time, torch
sys.path.insert(0, "/home/green-gpu/bonsai-pilot")
from transformers import AutoModelForCausalLM, AutoTokenizer
from ternary_qat import convert_to_ternary, freeze_non_ternary
from eval_probe_wide import PROMPTS, score

MODEL = "/home/green-gpu/bonsai-reveng/models/qwen3-orig"
CKPT = "/home/green-gpu/bonsai-pilot/full_train.ckpt"
LOG = "/home/green-gpu/bonsai-pilot/eval_track_wide_log.jsonl"
DEV = "cuda:0"  # set via CUDA_VISIBLE_DEVICES
SYS = "You are a helpful, precise assistant."

def main():
    tok = AutoTokenizer.from_pretrained(MODEL)
    print("[eval_track_wide] loading + ternarizing model...", flush=True)
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16)
    model = convert_to_ternary(model)
    model = freeze_non_ternary(model)
    model = model.to(DEV)
    model.eval()
    model.config.use_cache = True

    ck = torch.load(CKPT, map_location="cpu")
    own = dict(model.named_parameters())
    for k, v in ck["model"].items():
        if k in own:
            own[k].data.copy_(v.to(own[k].dtype))
    step = int(ck.get("step", -1)); tok_count = int(ck.get("tok_count", -1))
    print(f"[eval_track_wide] checkpoint step={step} tok_count={tok_count} | {len(PROMPTS)} prompts", flush=True)

    im_end = tok.convert_tokens_to_ids("<|im_end|>")
    results = []
    t0 = time.time()
    with torch.no_grad():
        for i, item in enumerate(PROMPTS):
            messages = [{"role": "system", "content": SYS}, {"role": "user", "content": item["q"]}]
            text = tok.apply_chat_template(messages, tools=item.get("tools"), tokenize=False,
                                            add_generation_prompt=True, enable_thinking=False)
            ids = tok(text, return_tensors="pt", add_special_tokens=False).input_ids.to(DEV)
            out = model.generate(ids, max_new_tokens=80, do_sample=False,
                                  pad_token_id=tok.eos_token_id, eos_token_id=im_end)
            ans = tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True)
            ok = score(item, ans)
            results.append({"cat": item["cat"], "q": item["q"], "a": ans, "ok": ok})
            tag = "" if ok is None else (" [OK]" if ok else " [X]")
            print(f"  [{i+1}/{len(PROMPTS)} {item['cat']}]{tag} {item['q'][:60]!r} -> {ans[:140]!r}", flush=True)
    dt = time.time() - t0

    cats = {}
    for r in results:
        c = cats.setdefault(r["cat"], {"n": 0, "scored": 0, "correct": 0})
        c["n"] += 1
        if r["ok"] is not None:
            c["scored"] += 1
            c["correct"] += int(r["ok"])

    record = {"ts": time.time(), "step": step, "tok_count": tok_count, "results": results,
              "summary": {c: {"correct": v["correct"], "scored": v["scored"], "n": v["n"]} for c, v in cats.items()}}
    with open(LOG, "a") as f:
        f.write(json.dumps(record) + "\n")

    print(f"\n=== eval_track_wide @ step {step} ({dt:.0f}s) ===", flush=True)
    for c, v in cats.items():
        if v["scored"]:
            print(f"  {c:14s} {v['correct']}/{v['scored']} scored (of {v['n']})", flush=True)
        else:
            print(f"  {c:14s} n={v['n']} (open-ended, not auto-scored)", flush=True)
    print(f"\nlogged -> {LOG}", flush=True)

if __name__ == "__main__":
    main()
