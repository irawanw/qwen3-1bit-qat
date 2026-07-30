"""Prompts that make the TEACHER author multiple-choice questions, then reformat its
output into question -> answer training records.

Why not template the MCQs: the first attempt built them from a fixed "correct" string
plus generic distractors, e.g.

    In health, which statement about the mechanism of vaccines is most accurate?
    A. The standard treatment of the mechanism of vaccines in health applies here.   <- "correct"
    B. The two quantities are always exactly equal.

The right answer is a tautology restating the topic, so a model trained on it learns
"pick the option that names the subject" -- a shortcut that is precisely WRONG on ARC-C
and MMLU-Pro. 9,004 such records were generated and discarded before caching.

Here the teacher supplies the question, the distractors, the answer and the explanation.
`reformat_mcq.py` then splits its output into a user turn (question + options + the same
instruction the benchmarks use) and an assistant turn (letter + explanation), so the
training example has the exact shape of the evaluation prompt. One generation pass.

Output records are contamination-audited AFTER generation -- a teacher writing about
photosynthesis can coincidentally reproduce an ARC test item, and only checking the
final text catches that.
"""
import argparse
import json
import random

random.seed(20260730)

FORMAT = """Write one multiple-choice question about {t}{ctx}.

Use EXACTLY this format and nothing else:
QUESTION: <the question>
A. <option>
B. <option>
C. <option>
D. <option>
ANSWER: <single letter A-D>
EXPLANATION: <2-3 sentences explaining why that option is correct>

Requirements: exactly one option is correct; the other three must be plausible and
factually wrong, not obviously silly; do not mention which is correct inside the options.
Place the correct option at {letter}, so ANSWER must be {letter}."""

# The letter is dictated and cycled uniformly. Left to itself the teacher answers
# A 35% / B 32% / C 25% / D 7% (measured on a 1,000-prompt probe), and a model trained on
# that learns "rarely D" -- the same class of fake shortcut as the tautological options
# this file replaced. Dictating the slot makes the label uniform by construction and
# keeps the explanation consistent with it, which post-hoc shuffling would not.
LETTERS = "ABCD"

# reuse the topic banks so coverage matches the open-ended half
from make_data_v6_prompts import ACADEMIC_TOPICS, SCIENCE_TOPICS


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/home/green-gpu/bonsai-pilot/prompts_v6_mcq.jsonl")
    ap.add_argument("--science", type=int, default=8000)
    ap.add_argument("--academic", type=int, default=12000)
    a = ap.parse_args()

    rows = []
    for i in range(a.science):
        subj = random.choice(list(SCIENCE_TOPICS))
        t = random.choice(SCIENCE_TOPICS[subj])
        rows.append({"cat": "science_mcq", "tools": None,
                     "q": FORMAT.format(t=t, ctx=", at the level of a school science exam",
                                        letter=LETTERS[i % 4])})
    for i in range(a.academic):
        subj = random.choice(list(ACADEMIC_TOPICS))
        t = random.choice(ACADEMIC_TOPICS[subj])
        rows.append({"cat": "academic_mcq", "tools": None,
                     "q": FORMAT.format(t=t, ctx=f", at the level of a university {subj} exam",
                                        letter=LETTERS[i % 4])})
    random.shuffle(rows)
    with open(a.out, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print(f"[mcq] wrote {len(rows):,} MCQ-authoring prompts -> {a.out}")
    print("   NEXT: teacher_selfdistill.py --prompts <this> --out corpus_v6_mcq_raw.jsonl")
    print("         then reformat_mcq.py, then slq_bridge.audit_prompts on the RESULT")


if __name__ == "__main__":
    main()
