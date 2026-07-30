"""Corpus v4 -- big + diverse, for a 12-hour training run that keeps PROGRESSING
instead of memorizing a tiny set.

Design:
  * Bulk = high-variety CORRECT arithmetic (random operands -> effectively unlimited
    unique examples). Includes single-digit ops and many phrasings so the model
    generalizes AND the trivial "what is 2+2" gap is covered.
  * Full GSM8K train split (7473) for multi-step word reasoning.
  * Handcrafted code (Python/JS/PHP/SQL/C++) + facts + instructions from make_data.
  * Think-block format: assistant turn = <think>\\n\\n</think>\\n\\n{answer}, matching
    the enable_thinking=False path so the teacher predicts the ANSWER (not <think>).
Every answer is correct by construction; the FP16 teacher still supplies the soft
targets during caching, but the ground-truth text is right so CE + KL agree.
"""
import json, random, re
random.seed(20260719)
import make_data as v1

SYS = "You are a helpful, precise assistant."

def to_chat(q, a):
    return (f"<|im_start|>system\n{SYS}<|im_end|>\n"
            f"<|im_start|>user\n{q}<|im_end|>\n"
            f"<|im_start|>assistant\n<think>\n\n</think>\n\n{a}<|im_end|>\n")

# ---------------- arithmetic: correct, varied phrasing, small + large ----------------
ADD_Q = ["What is {a} + {b}?", "Compute {a} + {b}.", "Calculate {a} plus {b}.",
         "Add {a} and {b}.", "What is the sum of {a} and {b}?"]
SUB_Q = ["What is {a} - {b}?", "Compute {a} - {b}.", "Calculate {a} minus {b}.",
         "Subtract {b} from {a}.", "What is {a} take away {b}?"]
MUL_Q = ["What is {a} * {b}?", "Compute {a} x {b}.", "Calculate {a} times {b}.",
         "Multiply {a} by {b}.", "What is the product of {a} and {b}?"]
DIV_Q = ["What is {a} / {b}?", "Compute {a} divided by {b}.", "Calculate {a} / {b}.",
         "Divide {a} by {b}.", "What is {a} over {b}?"]

def _operands():
    # mix scales so both trivial (2+2) and harder cases appear
    scale = random.random()
    if scale < 0.30:   return random.randint(1, 9), random.randint(1, 9)
    if scale < 0.65:   return random.randint(10, 99), random.randint(1, 99)
    if scale < 0.90:   return random.randint(100, 999), random.randint(2, 999)
    return random.randint(1000, 99999), random.randint(2, 9999)

def gen_add():
    a, b = _operands(); return random.choice(ADD_Q).format(a=a, b=b), f"{a} + {b} = {a+b}."
def gen_sub():
    a, b = _operands()
    if b > a: a, b = b, a
    return random.choice(SUB_Q).format(a=a, b=b), f"{a} - {b} = {a-b}."
def gen_mul():
    a, b = _operands(); return random.choice(MUL_Q).format(a=a, b=b), f"{a} x {b} = {a*b}."
def gen_div():
    # ensure exact division
    b = random.randint(2, 20); k = random.randint(1, 500); a = b * k
    return random.choice(DIV_Q).format(a=a, b=b), f"{a} / {b} = {k}."
def gen_multistep():
    a, b, c = (random.randint(1, 50) for _ in range(3))
    op1, op2 = random.choice(["+", "+"]), random.choice(["+", "-"])
    val = a + b if op1 == "+" else a - b
    val = val + c if op2 == "+" else val - c
    q = f"What is {a} {op1} {b} {op2} {c}?"
    return q, f"{a} {op1} {b} = {a+b if op1=='+' else a-b}. Then {a+b if op1=='+' else a-b} {op2} {c} = {val}. The answer is {val}."

ARITH = [gen_add]*4 + [gen_sub]*3 + [gen_mul]*4 + [gen_div]*2 + [gen_multistep]*2

# ---------------- GSM8K train -> clean reasoning ----------------
def gsm8k_examples(path):
    for line in open(path):
        ex = json.loads(line); a = ex["answer"]
        num = a.split("####")[-1].strip().replace(",", "")
        reasoning = re.sub(r"<<[^>]*>>", "", a.split("####")[0]).strip()
        q = ex["question"].strip() + "\nSolve step by step and end with 'The answer is <number>.'"
        yield q, f"{reasoning}\nThe answer is {num}."

CODE = [v1.gen_python, v1.gen_javascript, v1.gen_php, v1.gen_sql, v1.gen_cpp]
MISC = [v1.gen_wordproblem, v1.gen_percent, v1.gen_fact, v1.gen_instruction]

def main(n_arith, n_code, n_misc, out):
    rows, seen = [], set()
    # GSM8K (all of it)
    n_gsm = 0
    for q, a in gsm8k_examples("/home/green-gpu/bonsai-pilot/bench/gsm8k_train.jsonl"):
        rows.append(to_chat(q, a)); n_gsm += 1
    # arithmetic (random -> essentially unlimited unique)
    got = 0; tries = 0
    while got < n_arith and tries < n_arith * 8:
        tries += 1; q, a = random.choice(ARITH)()
        if (q, a) in seen: continue
        seen.add((q, a)); rows.append(to_chat(q, a)); got += 1
    # code (template set is finite; take what unique exists)
    gc = 0; tries = 0
    while gc < n_code and tries < n_code * 60:
        tries += 1; q, a = random.choice(CODE)()
        if (q, a) in seen: continue
        seen.add((q, a)); rows.append(to_chat(q, a)); gc += 1
    # misc
    gm = 0; tries = 0
    while gm < n_misc and tries < n_misc * 60:
        tries += 1; q, a = random.choice(MISC)()
        if (q, a) in seen: continue
        seen.add((q, a)); rows.append(to_chat(q, a)); gm += 1
    random.shuffle(rows)
    with open(out, "w") as f:
        for r in rows: f.write(json.dumps({"text": r}) + "\n")
    print(f"[make_data_v4] wrote {len(rows)} examples -> {out}")
    print(f"  gsm8k={n_gsm}, arithmetic={got}, code={gc}, misc={gm}")

if __name__ == "__main__":
    import sys
    n_arith = int(sys.argv[1]) if len(sys.argv) > 1 else 25000
    n_code  = int(sys.argv[2]) if len(sys.argv) > 2 else 600
    n_misc  = int(sys.argv[3]) if len(sys.argv) > 3 else 1500
    main(n_arith, n_code, n_misc, "/home/green-gpu/bonsai-pilot/corpus_v4.jsonl")
