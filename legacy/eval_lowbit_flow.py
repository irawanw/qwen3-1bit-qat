"""Evaluate FP, 3.3-bit bridge, 1-bit RTN, or healed bridge->binary Qwen3-1.7B.

This is intentionally small and repeatable. The staged runner uses this for:
  teacher -> q3 bridge -> q1 RTN -> healed q1 checkpoints.
"""
import argparse
import json
import os
import re
import sys
import tempfile
import subprocess
import time

import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, "/home/green-gpu/bonsai-pilot")
from lowbit_qat import (
    convert_lowbit,
    freeze_for_lowbit,
    bake_lowbit_for_inference,
    set_bridge_alpha,
    quant_error_report,
    weighted_symmetric_nbit,
    choose_symmetric_nbit_shrink,
)

MODEL = "/home/green-gpu/bonsai-pilot/models/qwen3-orig"
BENCH = "/home/green-gpu/bonsai-pilot/bench"
SYS = "You are a helpful, precise assistant."


TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")


def bridge_bits_for_name(name):
    child = name.rsplit(".", 1)[-1]
    if child in ("q_proj", "k_proj", "v_proj", "o_proj", "down_proj"):
        return 4
    return 3


@torch.no_grad()
def collect_activation_stats(model, args):
    ids_np = None
    att_np = None
    if os.path.isdir(args.cache):
        import numpy as np
        ids_np = np.load(os.path.join(args.cache, "ids.npy"), mmap_mode="r")
        att_np = np.load(os.path.join(args.cache, "att.npy"), mmap_mode="r")
    else:
        raise SystemExit(f"--cache must be extracted cache dir for calibrated bridge: {args.cache}")

    sums = {}
    counts = {}
    hooks = []

    def make_hook(name):
        def hook(_module, inputs, _output):
            x = inputs[0].detach().float()
            flat = x.reshape(-1, x.shape[-1])
            sums[name] = sums.get(name, torch.zeros(flat.shape[-1], device="cpu"))
            counts[name] = counts.get(name, 0) + flat.shape[0]
            sums[name] += flat.pow(2).sum(dim=0).cpu()
        return hook

    for name, module in model.named_modules():
        if isinstance(module, nn.Linear) and name.rsplit(".", 1)[-1] in TARGETS:
            hooks.append(module.register_forward_hook(make_hook(name)))

    model.eval()
    done = 0
    for i in range(min(args.calib_seqs, ids_np.shape[0])):
        n = int(att_np[i].sum())
        if n < 2:
            continue
        m = min(n, args.calib_len)
        ids = torch.from_numpy(ids_np[i:i + 1, :m].copy()).long().to(args.dev)
        att = torch.from_numpy(att_np[i:i + 1, :m].copy()).long().to(args.dev)
        model(ids, attention_mask=att, use_cache=False)
        done += 1
        if done % 25 == 0:
            print(f"[q3cal] collected activation stats {done}/{args.calib_seqs}", flush=True)

    for h in hooks:
        h.remove()
    stats = {name: (sums[name] / max(counts[name], 1)).clamp_min(1e-8) for name in sums}
    print(f"[q3cal] collected stats for {len(stats)} linears from {done} seqs", flush=True)
    return stats


@torch.no_grad()
def bake_calibrated_bridge(model, stats, mixed=False, dtype=torch.bfloat16):
    n = 0
    rels = []
    for parent_name, module in model.named_modules():
        for child_name, child in list(module.named_children()):
            full = f"{parent_name}.{child_name}" if parent_name else child_name
            if isinstance(child, nn.Linear) and child_name in TARGETS:
                h = stats.get(full)
                if h is None:
                    continue
                w = child.weight.detach()
                bits = bridge_bits_for_name(full) if mixed else 3
                q = weighted_symmetric_nbit(w, h.to(w.device), bits).to(dtype)
                denom = w.float().pow(2).mean().sqrt().clamp_min(1e-8)
                rels.append(((q.float() - w.float()).pow(2).mean().sqrt() / denom).item())
                lin = nn.Linear(child.in_features, child.out_features, bias=child.bias is not None).to(w.device, dtype)
                lin.weight.data.copy_(q)
                if child.bias is not None:
                    lin.bias.data.copy_(child.bias.to(dtype))
                setattr(module, child_name, lin)
                n += 1
    label = "qmixcal" if mixed else "q3cal"
    print(f"[{label}] baked {n} calibrated bridge linears | rel_rmse avg={sum(rels)/max(len(rels),1):.4f}", flush=True)
    return model


@torch.no_grad()
def choose_bridge_shrinks(model, stats, mixed=False):
    shrinks = {}
    bit_map = {}
    for name, module in model.named_modules():
        if isinstance(module, nn.Linear) and name in stats:
            bits = bridge_bits_for_name(name) if mixed else 3
            sh = choose_symmetric_nbit_shrink(module.weight.detach(), stats[name].to(module.weight.device), bits)
            if sh is not None:
                shrinks[name] = sh.cpu()
                bit_map[name] = bits
    print(f"[eval-lowbit] prepared {len(shrinks)} bridge shrink buffers | mixed={mixed}", flush=True)
    return shrinks, bit_map


def load_model(args):
    dtype = torch.float16 if args.mode == "teacher" else torch.bfloat16
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=dtype)
    if args.mode in ("q3cal", "qmixcal"):
        model = model.to(args.dev).eval()
        stats = collect_activation_stats(model, args)
        model = bake_calibrated_bridge(model, stats, mixed=args.mode == "qmixcal", dtype=torch.bfloat16)
    elif args.mode != "teacher":
        q3_shrinks, bridge_bits = None, None
        if args.mode == "healed" and args.alpha < 1.0:
            model = model.to(args.dev).eval()
            stats = collect_activation_stats(model, args)
            q3_shrinks, bridge_bits = choose_bridge_shrinks(model, stats, mixed=args.mixed_bridge)
            model = model.cpu()
            torch.cuda.empty_cache()
        mode = args.mode if args.mode in ("q3", "q3s", "q1") else "bridge_binary"
        model = convert_lowbit(model, mode, q3_shrinks=q3_shrinks, bridge_bits=bridge_bits)
        model = freeze_for_lowbit(model)
        if args.mode == "healed":
            ck = torch.load(args.ckpt, map_location="cpu")
            sd = ck["model"] if isinstance(ck, dict) and "model" in ck else ck
            own = dict(model.named_parameters())
            n = 0
            for k, v in sd.items():
                if k in own:
                    own[k].data.copy_(v.to(own[k].dtype))
                    n += 1
            set_bridge_alpha(model, args.alpha)
            print(f"[eval-lowbit] loaded {n}/{len(sd)} params from {args.ckpt}; alpha={args.alpha}")
        rows = quant_error_report(model)
        if rows:
            avg = sum(r[2] for r in rows) / len(rows)
            worst = max(rows, key=lambda x: x[2])
            print(f"[eval-lowbit] quant_rel_rmse avg={avg:.4f} worst={worst[0]}:{worst[2]:.4f}")
        model = bake_lowbit_for_inference(model, dtype=torch.bfloat16)
    model = model.to(args.dev).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model


@torch.no_grad()
def chat(model, tok, user, dev, max_new):
    enc = tok.apply_chat_template(
        [{"role": "system", "content": SYS}, {"role": "user", "content": user}],
        add_generation_prompt=True,
        enable_thinking=False,
        return_tensors="pt",
        return_dict=True,
    )
    ids = enc["input_ids"].to(dev)
    am = enc["attention_mask"].to(dev)
    out = model.generate(
        ids,
        attention_mask=am,
        max_new_tokens=max_new,
        do_sample=False,
        pad_token_id=tok.eos_token_id,
        use_cache=True,
    )
    return tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True)


def gsm8k_gold(ans):
    return ans.split("####")[-1].strip().replace(",", "")


def extract_num(text):
    m = re.findall(r"answer is[^\d\-]*(-?\d[\d,]*\.?\d*)", text, re.IGNORECASE)
    cand = m[-1] if m else None
    if cand is None:
        nums = re.findall(r"-?\d[\d,]*\.?\d*", text.replace(",", ""))
        cand = nums[-1] if nums else None
    return cand.replace(",", "").rstrip(".") if cand else None


def eval_gsm8k(model, tok, dev, n, dump_samples=False):
    data = [json.loads(l) for l in open(f"{BENCH}/gsm8k_test.jsonl")][:n]
    correct = 0
    t0 = time.time()
    for i, ex in enumerate(data):
        prompt = ex["question"] + "\nSolve step by step and end with 'The answer is <number>.'"
        gen = chat(model, tok, prompt, dev, max_new=320)
        pred = extract_num(gen)
        gold = gsm8k_gold(ex["answer"])
        try:
            ok = pred is not None and abs(float(pred) - float(gold)) < 1e-4
        except ValueError:
            ok = pred == gold
        correct += int(ok)
        if dump_samples:
            print(f"[gsm8k sample {i+1}] pred={pred!r} gold={gold!r} ok={ok}\n{gen[:900]}\n---", flush=True)
        if (i + 1) % 5 == 0 or i == 0:
            dt = time.time() - t0
            print(f"[gsm8k {i+1}/{len(data)}] {correct}/{i+1}={correct/(i+1):.3f} | {dt/(i+1):.1f}s/ex", flush=True)
    return correct / max(len(data), 1)


def run_code(program, timeout=8):
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as f:
        f.write(program)
        path = f.name
    try:
        r = subprocess.run([sys.executable, path], capture_output=True, timeout=timeout, text=True)
        return r.returncode == 0
    except Exception:
        return False
    finally:
        os.unlink(path)


def extract_code(text):
    m = re.search(r"```(?:python)?\n(.*?)```", text, re.DOTALL)
    if m:
        return m.group(1)
    m = re.search(r"```(?:python)?\n(.*)$", text, re.DOTALL)
    if m:
        return m.group(1)
    m = re.search(r"(?m)^(?:from |import |def |class ).*", text)
    return text[m.start():] if m else text


def eval_humaneval(model, tok, dev, n):
    data = [json.loads(l) for l in open(f"{BENCH}/humaneval.jsonl")][:n]
    passed = 0
    t0 = time.time()
    for i, ex in enumerate(data):
        gen = chat(model, tok, "Complete this Python function. Return the full function in a ```python code block.\n\n" + ex["prompt"], dev, 640)
        program = extract_code(gen) + "\n" + ex["test"] + f"\ncheck({ex['entry_point']})\n"
        passed += int(run_code(program))
        if (i + 1) % 5 == 0 or i == 0:
            dt = time.time() - t0
            print(f"[he {i+1}/{len(data)}] {passed}/{i+1}={passed/(i+1):.3f} | {dt/(i+1):.1f}s/ex", flush=True)
    return passed / max(len(data), 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=["teacher", "q3", "q3s", "q3cal", "qmixcal", "q1", "healed"])
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--ckpt", default="")
    ap.add_argument("--alpha", type=float, default=1.0)
    ap.add_argument("--dev", default="cuda:0")
    ap.add_argument("--cache", default="/home/green-gpu/bonsai-pilot/teacher_cache_v6_npy")
    ap.add_argument("--calib-seqs", type=int, default=128)
    ap.add_argument("--calib-len", type=int, default=128)
    ap.add_argument("--mixed-bridge", action="store_true")
    ap.add_argument("--gsm8k", type=int, default=20)
    ap.add_argument("--humaneval", type=int, default=10)
    ap.add_argument("--dump-samples", action="store_true")
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(args.model)
    model = load_model(args)
    print(f"=== LOWBIT EVAL mode={args.mode} gsm8k={args.gsm8k} humaneval={args.humaneval} ===", flush=True)
    g = eval_gsm8k(model, tok, args.dev, args.gsm8k, args.dump_samples) if args.gsm8k else None
    h = eval_humaneval(model, tok, args.dev, args.humaneval) if args.humaneval else None
    print(f"[RESULT] mode={args.mode} GSM8K={g} HumanEval={h}", flush=True)


if __name__ == "__main__":
    main()
