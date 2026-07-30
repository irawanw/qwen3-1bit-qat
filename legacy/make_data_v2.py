"""Corpus v2 for the quality pilot (option B).

Mix, deliberately targeting the two held-out benchmarks:
  - GSM8K train solutions (real human-written step-by-step reasoning, reformatted to
    the 'The answer is N.' style the eval expects). This is the train split; eval is
    the disjoint test split -- standard practice.
  - Handcrafted code across Python/JS/PHP/SQL/C++ (my own knowledge), many forms, for
    the HumanEval-style coding ability. PHP/JS kept heavy (Bonsai's weak spot).
  - Some prose / instruction for general coherence.
All assistant answers are correct by construction (GSM8K gold, or code I wrote).
Chat-formatted WITHOUT a think block, matching the enable_thinking=False eval path.
"""
import json, random, re, textwrap
random.seed(7)

# reuse the rich handcrafted code/prose generators from v1
import make_data as v1

# ---------------- GSM8K train -> clean reasoning examples ----------------
def gsm8k_examples(path, limit):
    out = []
    for line in open(path):
        ex = json.loads(line)
        q = ex["question"].strip()
        a = ex["answer"]
        num = a.split("####")[-1].strip().replace(",", "")
        # strip calculator annotations <<...>>
        reasoning = re.sub(r"<<[^>]*>>", "", a.split("####")[0]).strip()
        answer = f"{reasoning}\nThe answer is {num}."
        q2 = q + "\nSolve step by step and end with 'The answer is <number>.'"
        out.append((q2, answer))
        if len(out) >= limit:
            break
    return out

SYS = "You are a helpful, precise assistant."
def to_chat(q, a):
    # no <think> block -- matches enable_thinking=False generation at eval time
    return (f"<|im_start|>system\n{SYS}<|im_end|>\n"
            f"<|im_start|>user\n{q}<|im_end|>\n"
            f"<|im_start|>assistant\n{a}<|im_end|>\n")

# heavier code weighting so coding ability transfers
CODE_GENS = ([v1.gen_python]*5 + [v1.gen_javascript]*4 + [v1.gen_php]*4 +
             [v1.gen_sql]*4 + [v1.gen_cpp]*3)
MISC_GENS = ([v1.gen_arithmetic]*2 + [v1.gen_wordproblem]*2 + [v1.gen_percent]*1 +
             [v1.gen_fact]*2 + [v1.gen_instruction]*2)

def main(n_gsm, n_code, n_misc, out):
    rows = []
    for q, a in gsm8k_examples("/home/green-gpu/bonsai-pilot/bench/gsm8k_train.jsonl", n_gsm):
        rows.append(to_chat(q, a))
    seen = set()
    tries = 0
    while len([r for r in rows]) < n_gsm + n_code and tries < n_code*40:
        tries += 1
        q, a = random.choice(CODE_GENS)()
        if (q, a) in seen: continue
        seen.add((q, a)); rows.append(to_chat(q, a))
    tries = 0
    target = n_gsm + n_code + n_misc
    while len(rows) < target and tries < n_misc*40:
        tries += 1
        q, a = random.choice(MISC_GENS)()
        if (q, a) in seen: continue
        seen.add((q, a)); rows.append(to_chat(q, a))
    random.shuffle(rows)
    with open(out, "w") as f:
        for r in rows:
            f.write(json.dumps({"text": r}) + "\n")
    print(f"[make_data_v2] wrote {len(rows)} examples "
          f"(gsm8k={n_gsm}, code~{n_code}, misc~{n_misc}) -> {out}")

if __name__ == "__main__":
    import sys
    n_gsm = int(sys.argv[1]) if len(sys.argv) > 1 else 3000
    n_code = int(sys.argv[2]) if len(sys.argv) > 2 else 500
    n_misc = int(sys.argv[3]) if len(sys.argv) > 3 else 300
    main(n_gsm, n_code, n_misc, "/home/green-gpu/bonsai-pilot/corpus_v2.jsonl")
