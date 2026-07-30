"""Turn teacher-authored MCQs into question -> answer training records.

Input:  corpus produced by teacher_selfdistill.py on make_mcq_prompts.py output, where
        the assistant turn holds QUESTION/A-D/ANSWER/EXPLANATION.
Output: records whose USER turn is the question plus options plus the same instruction
        the benchmarks use, and whose ASSISTANT turn is the letter plus explanation --
        i.e. the exact shape of an ARC-C / MMLU-Pro prompt, which corpus_v5 never had.
        (The pilot failed ARC-C with 76.7% UNPARSEABLE answers, below the random floor.)

Anything that does not parse cleanly, or whose stated answer letter is missing from the
options, is DROPPED and counted rather than patched -- a malformed example teaches a
malformed format.
"""
import argparse
import json
import re

from transformers import AutoTokenizer

SYS = "You are a helpful, precise assistant."
INSTRUCTION = "Answer with the letter of the correct option, then explain briefly."

Q_RE = re.compile(r"QUESTION:\s*(.+?)\s*(?=\n\s*A\.)", re.S)
OPT_RE = re.compile(r"^\s*([A-D])\.\s*(.+?)\s*$", re.M)
ANS_RE = re.compile(r"ANSWER:\s*\(?([A-D])\)?", re.S)
EXP_RE = re.compile(r"EXPLANATION:\s*(.+)", re.S)


def parse(assistant_text):
    t = assistant_text.replace("**", "").strip()
    q = Q_RE.search(t)
    ans = ANS_RE.search(t)
    exp = EXP_RE.search(t)
    if not (q and ans and exp):
        return None, "missing_field"
    head = t[: ans.start()]
    opts = OPT_RE.findall(head)
    seen = {}
    for letter, body in opts:
        if letter not in seen and body:
            seen[letter] = body.strip()
    if sorted(seen) != ["A", "B", "C", "D"]:
        return None, "bad_options"
    if ans.group(1) not in seen:
        return None, "answer_not_an_option"
    question = q.group(1).strip()
    if len(question) < 15:
        return None, "question_too_short"
    explanation = exp.group(1).strip()
    if len(explanation) < 20:
        return None, "explanation_too_short"
    return {"question": question, "options": seen,
            "answer": ans.group(1), "explanation": explanation}, None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="/home/green-gpu/bonsai-pilot/models/qwen3-orig")
    ap.add_argument("--raw", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--balance", action="store_true",
                    help="keep an equal number of records per answer letter")
    a = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(a.model)
    kept, reasons = 0, {}
    ans_dist = {}
    # Balance by SELECTION, not by rotating options: 46.7% of explanations name the letter
    # outright ("option B is correct"), so permuting the options would contradict the text
    # in half the records. Dictating the slot in the prompt only got the teacher to
    # A 15.8% / B 29.6% / C 28.5% / D 26.2%, so we over-generate and keep an equal number
    # per letter. Requires --balance and a two-pass read.
    quota = None
    if a.balance:
        pre = {}
        with open(a.raw) as f:
            for line in f:
                d = json.loads(line)
                at = d["text"].split("<|im_start|>assistant", 1)[-1].split("<|im_end|>", 1)[0]
                rec, _ = parse(at.replace("<think>", "").replace("</think>", ""))
                if rec:
                    pre[rec["answer"]] = pre.get(rec["answer"], 0) + 1
        cap = min(pre.get(L, 0) for L in "ABCD") if pre else 0
        quota = {L: cap for L in "ABCD"}
        print(f"[reformat] balancing: parsed {pre}, capping each letter at {cap:,} "
              f"-> {4*cap:,} of {sum(pre.values()):,} usable")
    with open(a.raw) as f, open(a.out, "w") as g:
        for line in f:
            d = json.loads(line)
            text = d["text"]
            assistant = text.split("<|im_start|>assistant", 1)[-1]
            assistant = assistant.split("<|im_end|>", 1)[0]
            assistant = assistant.replace("<think>", "").replace("</think>", "")
            rec, why = parse(assistant)
            if rec is None:
                reasons[why] = reasons.get(why, 0) + 1
                continue
            if quota is not None:
                if quota[rec["answer"]] <= 0:
                    reasons["over_quota"] = reasons.get("over_quota", 0) + 1
                    continue
                quota[rec["answer"]] -= 1
            user = (rec["question"] + "\n"
                    + "\n".join(f"{L}. {rec['options'][L]}" for L in "ABCD")
                    + f"\n\n{INSTRUCTION}")
            reply = f"{rec['answer']}. {rec['options'][rec['answer']]}\n\n{rec['explanation']}"
            # rebuild through the canonical template, exactly as teacher_selfdistill does,
            # so the corpus text is byte-for-byte what the teacher is conditioned on
            prompt = tok.apply_chat_template(
                [{"role": "system", "content": SYS}, {"role": "user", "content": user}],
                tools=None, tokenize=False, add_generation_prompt=True, enable_thinking=False)
            g.write(json.dumps({"text": prompt + reply + "<|im_end|>\n",
                                "cat": d.get("cat", "mcq").replace("_mcq", "") + "_mcq"}) + "\n")
            kept += 1
            ans_dist[rec["answer"]] = ans_dist.get(rec["answer"], 0) + 1

    total = kept + sum(reasons.values())
    print(f"[reformat] kept {kept:,} / {total:,} ({100*kept/max(total,1):.1f}%)")
    for k, v in sorted(reasons.items(), key=lambda x: -x[1]):
        print(f"   dropped {k:24s} {v:,}")
    print(f"   answer letter distribution: {dict(sorted(ans_dist.items()))}")
    if kept:
        shares = {L: ans_dist.get(L, 0) / kept for L in "ABCD"}
        hi, lo = max(shares.values()), min(shares.values())
        print(f"   letter shares: " + "  ".join(f"{L} {100*v:.1f}%" for L, v in shares.items()))
        # both directions matter: an over-represented letter is a guessable shortcut and an
        # under-represented one teaches the model to avoid it
        if hi > 0.35 or lo < 0.15:
            print(f"   <-- SKEWED (max {100*hi:.1f}%, min {100*lo:.1f}%); target is 25% each")
        else:
            print(f"   balanced (max {100*hi:.1f}%, min {100*lo:.1f}%)")


if __name__ == "__main__":
    main()
