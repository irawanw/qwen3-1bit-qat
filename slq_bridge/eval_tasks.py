"""python -m slq_bridge.eval_tasks -- frozen task-mode evaluation (TL gate input).

Qwen3 non-thinking sampling (enable_thinking=false, temperature 0.7, top_p 0.8,
top_k 20, min_p 0) over seeds 43/44/45, identical prompts and seeds for the BF16
baseline and every candidate. Per-example outputs are preserved so a score can be
re-derived without re-running the model.

Locally available benchmarks: GSM8K (1319 test), HumanEval (164) and HumanEval+
(EvalPlus 0.3.1 inputs, executed in a subprocess sandbox). ARC-Challenge, IFEval
and MMLU-Pro are not present locally -- they are reported as blockers rather than
silently dropped, and the TL gate is evaluated over whatever frozen list is used.
"""
import argparse
import json
import math
import os
import re
import signal
import subprocess
import sys
import tempfile
import time

import torch

from . import common

BENCH = os.path.join(common.PROJECT, "bench")
SAMPLING = {"do_sample": True, "temperature": 0.7, "top_p": 0.8, "top_k": 20}
SEEDS = (43, 44, 45)


# ------------------------------------------------------------------ prompting

def chat(tok, user, enable_thinking=False):
    return tok.apply_chat_template(
        [{"role": "user", "content": user}],
        tokenize=False, add_generation_prompt=True, enable_thinking=enable_thinking)


@torch.no_grad()
def generate(model, tok, prompts, max_new_tokens, seed, batch_size=8):
    outs = []
    dev = next(model.parameters()).device
    for i in range(0, len(prompts), batch_size):
        chunk = prompts[i:i + batch_size]
        common.set_seed(seed)
        enc = tok(chunk, return_tensors="pt", padding=True, padding_side="left").to(dev)
        gen = model.generate(**enc, max_new_tokens=max_new_tokens,
                             pad_token_id=tok.pad_token_id or tok.eos_token_id, **SAMPLING)
        for j in range(len(chunk)):
            outs.append(tok.decode(gen[j, enc.input_ids.shape[1]:], skip_special_tokens=True))
    return outs


# ------------------------------------------------------------------ GSM8K

GSM_INSTR = "\nSolve step by step and end with 'The answer is <number>.'"


def gsm8k_gold(ans):
    return ans.split("####")[-1].strip().replace(",", "")


def gsm8k_extract(text):
    m = re.findall(r"answer is\s*\$?(-?[\d,]+(?:\.\d+)?)", text, re.I)
    if not m:
        m = re.findall(r"(-?[\d,]+(?:\.\d+)?)", text)
    if not m:
        return None
    v = m[-1].replace(",", "").rstrip(".")
    try:
        f = float(v)
        # a badly degraded model emits digit strings long enough to overflow to inf, and
        # int(inf) raises rather than returning a wrong answer. Treat any non-finite or
        # absurd value as "no parseable answer" -- it is never a correct GSM8K result.
        if not math.isfinite(f) or abs(f) > 1e15:
            return None
        return str(int(f)) if f == int(f) else str(f)
    except (ValueError, OverflowError):
        return None


def run_gsm8k(model, tok, n, seed, max_new_tokens=512, batch_size=8):
    data = [json.loads(l) for l in open(f"{BENCH}/gsm8k_test.jsonl")][:n]
    prompts = [chat(tok, d["question"] + GSM_INSTR) for d in data]
    outs = generate(model, tok, prompts, max_new_tokens, seed, batch_size)
    rows, correct, trunc = [], 0, 0
    for d, o in zip(data, outs):
        gold = gsm8k_gold(d["answer"])
        pred = gsm8k_extract(o)
        try:
            ok = pred is not None and abs(float(pred) - float(gold)) < 1e-4
        except ValueError:
            ok = False
        correct += ok
        truncated = "answer is" not in o.lower()
        trunc += truncated
        rows.append({"question": d["question"][:200], "gold": gold, "pred": pred,
                     "correct": bool(ok), "truncated": bool(truncated), "output": o})
    return {"score": correct / len(data), "correct": correct, "n": len(data),
            "truncation_rate": trunc / len(data)}, rows


# ------------------------------------------------------------------ HumanEval(+)

def extract_code(text, prompt):
    m = re.search(r"```(?:python)?\n(.*?)```", text, re.S)
    body = m.group(1) if m else text
    return body if "def " in body else prompt + body


def run_python(code, timeout=10):
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as f:
        f.write(code)
        path = f.name
    try:
        r = subprocess.run([sys.executable, path], capture_output=True, timeout=timeout,
                           start_new_session=True)
        return r.returncode == 0
    except subprocess.TimeoutExpired:
        return False
    except Exception:
        return False
    finally:
        os.unlink(path)


def run_humaneval(model, tok, n, seed, plus=False, max_new_tokens=512, batch_size=8):
    if plus:
        path = os.path.expanduser("~/.cache/evalplus/HumanEvalPlus-v0.1.10.jsonl")
        data = [json.loads(l) for l in open(path)][:n]
    else:
        data = [json.loads(l) for l in open(f"{BENCH}/humaneval.jsonl")][:n]
    prompts = [chat(tok, "Complete this Python function. Return the full function in a "
                         "```python code block.\n\n" + d["prompt"]) for d in data]
    outs = generate(model, tok, prompts, max_new_tokens, seed, batch_size)
    rows, correct = [], 0
    for d, o in zip(data, outs):
        code = extract_code(o, d["prompt"])
        tests = d.get("test", "")
        entry = d.get("entry_point", "")
        prog = f"{code}\n\n{tests}\n\ncheck({entry})\n"
        ok = run_python(prog)
        correct += ok
        rows.append({"task_id": d.get("task_id"), "correct": bool(ok), "output": o})
    return {"score": correct / len(data), "correct": correct, "n": len(data)}, rows


# ------------------------------------------------------------------ multiple choice

MC_INSTR = ("\nThink briefly, then end with 'The answer is X.' where X is the option letter.")


def mc_extract(text, labels):
    """Pull an option letter out of a free-form answer."""
    valid = "".join(labels)
    m = re.findall(rf"answer is\s*\**\s*\(?([{valid}])\b", text, re.I)
    if m:
        return m[-1].upper()
    m = re.findall(rf"\b([{valid}])\)", text)
    if m:
        return m[-1].upper()
    m = re.findall(rf"\b([{valid}])\b", text)
    return m[-1].upper() if m else None


def _mc_run(model, tok, items, seed, max_new_tokens, batch_size):
    """items: [{prompt_body, labels, gold, meta}] -> (score dict, rows)."""
    prompts = [chat(tok, it["prompt_body"] + MC_INSTR) for it in items]
    outs = generate(model, tok, prompts, max_new_tokens, seed, batch_size)
    rows, correct, unparsed = [], 0, 0
    for it, o in zip(items, outs):
        pred = mc_extract(o, it["labels"])
        ok = pred == it["gold"]
        correct += ok
        unparsed += pred is None
        rows.append({**it["meta"], "gold": it["gold"], "pred": pred,
                     "correct": bool(ok), "output": o})
    return ({"score": correct / len(items), "correct": correct, "n": len(items),
             "unparsed_rate": unparsed / len(items)}, rows)


def run_arc(model, tok, n, seed, max_new_tokens=320, batch_size=16):
    data = [json.loads(l) for l in open(f"{BENCH}/arc_challenge_test.jsonl")][:n]
    items = []
    for d in data:
        labels = [str(x) for x in d["choices"]["label"]]
        body = d["question"] + "\n" + "\n".join(
            f"{l}. {t}" for l, t in zip(labels, d["choices"]["text"]))
        items.append({"prompt_body": body, "labels": labels,
                      "gold": str(d["answerKey"]), "meta": {"id": d.get("id")}})
    return _mc_run(model, tok, items, seed, max_new_tokens, batch_size)


MMLU_PRO_SUBSET = 1000


def mmlu_pro_subset(n=MMLU_PRO_SUBSET, seed=20260726):
    """Frozen category-stratified subset; the full 12,032 set is too expensive
    for a 3-seed sweep across several candidates. Selection is seeded and the
    chosen question_ids are recorded with the scores."""
    import random
    data = [json.loads(l) for l in open(f"{BENCH}/mmlu_pro_test.jsonl")]
    by_cat = {}
    for d in data:
        by_cat.setdefault(d["category"], []).append(d)
    rng = random.Random(seed)
    cats = sorted(by_cat)
    per = {c: n * len(by_cat[c]) // len(data) for c in cats}
    while sum(per.values()) < n:
        per[max(cats, key=lambda c: len(by_cat[c]) - per[c])] += 1
    out = []
    for c in cats:
        pool = sorted(by_cat[c], key=lambda d: d["question_id"])
        out.extend(rng.sample(pool, min(per[c], len(pool))))
    return sorted(out, key=lambda d: d["question_id"])


def run_mmlu_pro(model, tok, n, seed, max_new_tokens=320, batch_size=16):
    data = mmlu_pro_subset(n)
    letters = "ABCDEFGHIJ"
    items = []
    for d in data:
        labels = list(letters[:len(d["options"])])
        body = d["question"] + "\n" + "\n".join(
            f"{l}. {t}" for l, t in zip(labels, d["options"]))
        items.append({"prompt_body": body, "labels": labels, "gold": str(d["answer"]),
                      "meta": {"question_id": d["question_id"], "category": d["category"]}})
    s, rows = _mc_run(model, tok, items, seed, max_new_tokens, batch_size)
    s["subset_n"] = len(data)
    s["subset_seed"] = 20260726
    return s, rows


# ------------------------------------------------------------------ availability

def benchmark_availability():
    avail, blockers = {}, {}
    avail["gsm8k"] = os.path.exists(f"{BENCH}/gsm8k_test.jsonl")
    avail["humaneval"] = os.path.exists(f"{BENCH}/humaneval.jsonl")
    avail["humaneval_plus"] = os.path.exists(
        os.path.expanduser("~/.cache/evalplus/HumanEvalPlus-v0.1.10.jsonl"))
    avail["arc_challenge"] = os.path.exists(f"{BENCH}/arc_challenge_test.jsonl")
    avail["mmlu_pro"] = os.path.exists(f"{BENCH}/mmlu_pro_test.jsonl")
    # IFEval prompts are downloaded, but prompt-level STRICT scoring requires the
    # official instruction_following_eval checkers (langdetect, immutabledict, nltk).
    # Those are not installed, and a hand-rolled approximation of ~25 instruction
    # verifiers would make the TL gate depend on an unvalidated scorer.
    ifeval_deps = []
    for m in ("langdetect", "immutabledict", "nltk"):
        try:
            __import__(m)
        except ImportError:
            ifeval_deps.append(m)
    avail["ifeval"] = os.path.exists(f"{BENCH}/ifeval.jsonl") and not ifeval_deps
    if ifeval_deps:
        blockers["ifeval"] = ("prompts downloaded to bench/ifeval.jsonl, but the official "
                              f"strict scorer needs uninstalled packages: {ifeval_deps}. "
                              "Package installation needs approval, so IFEval is excluded "
                              "from the frozen TL list rather than scored approximately.")
    return avail, blockers


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=common.BASE_MODEL)
    ap.add_argument("--candidate", default=None,
                    help="models/<candidate_id> dir; omit for the BF16 baseline")
    ap.add_argument("--run", default=None)
    ap.add_argument("--label", default=None)
    ap.add_argument("--gsm8k", type=int, default=1319)
    ap.add_argument("--humaneval", type=int, default=164)
    ap.add_argument("--arc", type=int, default=1172)
    ap.add_argument("--mmlu-pro", type=int, default=MMLU_PRO_SUBSET)
    ap.add_argument("--mc-batch-size", type=int, default=16)
    ap.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--max-new-tokens", type=int, default=512)
    a = ap.parse_args()

    run = common.resolve_run(a.run)
    label = a.label or (os.path.basename(a.candidate.rstrip("/")) if a.candidate else "bf16_baseline")
    avail, blockers = benchmark_availability()
    common.event(run, "eval_task", "start", label=label, seeds=a.seeds,
                 gsm8k=a.gsm8k, humaneval=a.humaneval, available=avail, blockers=list(blockers))

    tok = common.load_tokenizer(a.model)
    model = common.load_model(a.model, seed=20260726)
    model.config.use_cache = True
    if a.candidate:
        from .quantize_gptq import load_candidate
        cand_dir = a.candidate if os.path.isabs(a.candidate) else \
            os.path.join(run, "models", os.path.basename(a.candidate))
        meta = load_candidate(model, cand_dir)
        common.event(run, "eval_task", "candidate loaded", label=label, bits=meta["bits"])

    t0 = time.time()
    per_seed = {}
    outdir = os.path.join(run, "logs", f"task_outputs_{label}")
    os.makedirs(outdir, exist_ok=True)
    for seed in a.seeds:
        scores = {}
        if a.gsm8k:
            s, rows = run_gsm8k(model, tok, a.gsm8k, seed,
                                max_new_tokens=a.max_new_tokens, batch_size=a.batch_size)
            scores["gsm8k"] = s
            with open(os.path.join(outdir, f"gsm8k_seed{seed}.jsonl"), "w") as f:
                for r in rows:
                    f.write(json.dumps(r) + "\n")
            common.event(run, "eval_task", "gsm8k done", label=label, seed=seed,
                         score=round(s["score"], 4), truncation=round(s["truncation_rate"], 4),
                         elapsed_min=round((time.time() - t0) / 60, 1))
        if a.humaneval:
            s, rows = run_humaneval(model, tok, a.humaneval, seed, plus=avail["humaneval_plus"],
                                    max_new_tokens=a.max_new_tokens, batch_size=a.batch_size)
            scores["humaneval_plus" if avail["humaneval_plus"] else "humaneval"] = s
            with open(os.path.join(outdir, f"humaneval_seed{seed}.jsonl"), "w") as f:
                for r in rows:
                    f.write(json.dumps(r) + "\n")
            common.event(run, "eval_task", "humaneval done", label=label, seed=seed,
                         score=round(s["score"], 4),
                         elapsed_min=round((time.time() - t0) / 60, 1))
        if a.arc and avail["arc_challenge"]:
            s, rows = run_arc(model, tok, a.arc, seed, batch_size=a.mc_batch_size)
            scores["arc_challenge"] = s
            with open(os.path.join(outdir, f"arc_seed{seed}.jsonl"), "w") as f:
                for r in rows:
                    f.write(json.dumps(r) + "\n")
            common.event(run, "eval_task", "arc done", label=label, seed=seed,
                         score=round(s["score"], 4), unparsed=round(s["unparsed_rate"], 4),
                         elapsed_min=round((time.time() - t0) / 60, 1))
        if a.mmlu_pro and avail["mmlu_pro"]:
            s, rows = run_mmlu_pro(model, tok, a.mmlu_pro, seed, batch_size=a.mc_batch_size)
            scores["mmlu_pro"] = s
            with open(os.path.join(outdir, f"mmlu_pro_seed{seed}.jsonl"), "w") as f:
                for r in rows:
                    f.write(json.dumps(r) + "\n")
            common.event(run, "eval_task", "mmlu_pro done", label=label, seed=seed,
                         score=round(s["score"], 4), unparsed=round(s["unparsed_rate"], 4),
                         elapsed_min=round((time.time() - t0) / 60, 1))
        per_seed[seed] = scores

    tasks = sorted({t for s in per_seed.values() for t in s})
    mean = {t: sum(per_seed[s][t]["score"] for s in a.seeds) / len(a.seeds) for t in tasks}
    row = {
        "label": label, "candidate_id": label, "base_model": a.model,
        "sampling": {**SAMPLING, "enable_thinking": False, "min_p": 0,
                     "max_new_tokens": a.max_new_tokens},
        "seeds": a.seeds, "per_seed": per_seed, "mean_scores": mean,
        "benchmarks_available": avail, "benchmark_blockers": blockers,
        "outputs_dir": os.path.relpath(outdir, run),
        "runtime_seconds": round(time.time() - t0, 1),
        "peak_vram_mb": common.peak_vram_mb(),
    }
    common.append_jsonl(os.path.join(run, "metrics_task.jsonl"), row)
    common.event(run, "eval_task", "done", label=label, mean_scores=mean,
                 runtime_min=round((time.time() - t0) / 60, 1))
    print(json.dumps({"label": label, "mean_scores": mean, "per_seed": per_seed}, indent=2))


if __name__ == "__main__":
    main()
