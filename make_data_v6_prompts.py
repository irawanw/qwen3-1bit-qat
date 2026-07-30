"""Prompt pool v6 -- fills the coverage holes the 20M pilot exposed.

Measured in reports/stage_c_pilot_20M.md: training repairs ONLY what it trains on. The
one eval domain absent from corpus_v5 (`general`) repaired 39% of its binarization damage
versus 62-78% for the four covered domains -- it started as the least damaged domain and
finished as the most. corpus_v5 is 49% code, 15% reasoning, 22% chat, 14% tools, and
0% science or academic prose, while the graded suite contains ARC-C (grade-school science)
and MMLU-Pro (14 academic subjects).

Two failure modes to fix, both measured on the pilot model:
  1. NO SUBJECT KNOWLEDGE. GSM8K 0.008, ARC-C 0.063.
  2. NO ANSWER FORMAT. 76.7% of ARC-C answers were unparseable -- the model could not
     emit a choice letter at all. So a large share of these prompts are multiple choice
     asking for exactly that, which corpus_v5 never contained.

Sources and contamination policy:
  * ARC-Challenge TRAIN (1,119 items) is used verbatim, exactly as gsm8k_train already is.
    ARC-C TEST is never touched.
  * MMLU-Pro has NO train split (test 12,032 / validation 70), so not one item is drawn
    from it. Its 14 category names are used only to decide which subjects to synthesise,
    and the questions are generated from templates + topic lists here.
  * Everything is re-checked by slq_bridge/audit_contamination.py against all five
    benchmarks before use. Generating a prompt is not evidence it is clean.

Output: prompts_v6.jsonl, {"cat","q","tools"} per line, weighted round-robin so a
time-limited consumer still sees the target category ratio.
"""
import json
import random

random.seed(20260730)

ARC_TRAIN = "/home/green-gpu/.cache/huggingface/datasets/allenai___ai2_arc/ARC-Challenge/0.0.0/210d026faf9955653af8916fad021475a3f00453/ai2_arc-train.arrow"

LETTERS = "ABCD"

# --------------------------------------------------------------------------- science
SCIENCE_TOPICS = {
    "physics": ["friction", "gravity", "magnetism", "electric circuits", "sound waves",
                "light refraction", "thermal conduction", "buoyancy", "simple machines",
                "states of matter", "energy transfer", "static electricity"],
    "chemistry": ["chemical reactions", "the periodic table", "acids and bases", "mixtures",
                  "solubility", "combustion", "atomic structure", "chemical bonding",
                  "conservation of mass", "phase changes"],
    "biology": ["photosynthesis", "cell division", "the water cycle", "food chains",
                "natural selection", "inherited traits", "the human digestive system",
                "ecosystems", "decomposers", "adaptation", "pollination"],
    "earth science": ["the rock cycle", "plate tectonics", "weather fronts", "erosion",
                      "the phases of the moon", "seasons", "fossils", "the carbon cycle",
                      "renewable energy", "ocean currents"],
}

SCIENCE_OPEN = [
    "Explain {t} in simple terms.",
    "Why does {t} happen?",
    "Give a real-world example of {t} and explain what is going on.",
    "A student is confused about {t}. Explain it clearly, step by step.",
    "What is the difference between {t} and a closely related process? Be precise.",
    "Describe an experiment that would demonstrate {t}.",
]

# --------------------------------------------------------------------- academic (MMLU-Pro)
ACADEMIC_TOPICS = {
    "law": ["consideration in contract law", "negligence", "the exclusionary rule",
            "strict liability", "judicial review", "mens rea", "due process",
            "intellectual property licensing", "the parol evidence rule"],
    "health": ["the mechanism of vaccines", "insulin regulation", "antibiotic resistance",
               "blood pressure regulation", "the immune response", "epidemiological study design",
               "drug half-life", "nutrient deficiency disorders"],
    "engineering": ["stress and strain in beams", "feedback control loops", "Ohm's law in circuits",
                    "fluid flow in pipes", "heat exchangers", "signal sampling",
                    "material fatigue", "gear ratios"],
    "economics": ["price elasticity of demand", "opportunity cost", "comparative advantage",
                  "inflation and interest rates", "market equilibrium", "externalities",
                  "diminishing marginal returns", "monetary policy"],
    "psychology": ["classical conditioning", "cognitive dissonance", "working memory",
                   "attachment theory", "the bystander effect", "reinforcement schedules",
                   "confirmation bias", "developmental stages"],
    "business": ["break-even analysis", "net present value", "supply chain bottlenecks",
                 "market segmentation", "depreciation methods", "agency costs",
                 "inventory turnover", "competitive moats"],
    "philosophy": ["utilitarianism versus deontology", "the problem of induction",
                   "free will and determinism", "the ship of Theseus", "epistemic justification",
                   "the is-ought distinction", "moral relativism"],
    "history": ["the causes of the Industrial Revolution", "the printing press's effects",
                "the Columbian Exchange", "the fall of the Western Roman Empire",
                "the Silk Road's economic role", "the Meiji Restoration",
                "the abolition of the transatlantic slave trade"],
    "computer science": ["hash tables", "big-O analysis", "deadlock conditions",
                         "TCP congestion control", "database normalisation", "garbage collection",
                         "public-key cryptography", "cache locality", "race conditions"],
    "math": ["the chain rule", "eigenvalues", "Bayes' theorem", "modular arithmetic",
             "convergence of series", "the pigeonhole principle", "linear independence",
             "conditional probability"],
}

ACADEMIC_OPEN = [
    "Explain {t} and why it matters in {s}.",
    "What is {t}? Give a concrete example.",
    "A student asks you to clarify {t}. Answer precisely, and note a common misconception.",
    "Compare {t} with a related concept in {s}, and say when each applies.",
    "Walk through how {t} is applied in practice, step by step.",
    "What would go wrong if someone ignored {t}?",
]

# ------------------------------------------------------------------------------ general
GENERAL_TOPICS = [
    "how vaccines are distributed", "why bridges use trusses", "how GPS determines position",
    "why the sky appears blue", "how compression algorithms work", "why bread rises",
    "how vaccines were historically discovered", "how tides are produced",
    "why metals conduct electricity", "how noise-cancelling headphones work",
    "why deserts get cold at night", "how a refrigerator moves heat",
    "how libraries classify books", "why some materials are transparent",
    "how sourdough fermentation works", "why glass is not a liquid",
    "how vaccines differ from antibiotics", "how earthquakes are measured",
    "why airplanes are pressurised", "how solar panels convert light",
]
GENERAL_OPEN = [
    "Write a short encyclopedic paragraph about {t}.",
    "Explain {t} to a curious adult with no background in the subject.",
    "Give a factual overview of {t}, including one common misunderstanding.",
    "Summarise what is known about {t} in a few precise sentences.",
]


def load_arc_train():
    import pyarrow as pa
    with pa.memory_map(ARC_TRAIN) as s:
        t = pa.ipc.open_stream(s).read_all()
    out = []
    for r in t.to_pylist():
        texts, labels = r["choices"]["text"], r["choices"]["label"]
        if len(texts) != 4:
            continue                                   # keep the format uniform
        opts = "\n".join(f"{LETTERS[i]}. {texts[i]}" for i in range(4))
        key = r["answerKey"]
        if key not in labels:
            continue
        out.append(f"{r['question'].strip()}\n{opts}\n\n"
                   f"Answer with the letter of the correct option, then explain briefly.")
    return out


def mcq(question, correct, distractors, tail="Answer with the letter of the correct option, "
                                             "then explain your reasoning briefly."):
    """Build a 4-option MCQ with the answer in a random slot."""
    opts = [correct] + list(distractors)[:3]
    while len(opts) < 4:
        opts.append("None of the above")
    random.shuffle(opts)
    body = "\n".join(f"{LETTERS[i]}. {o}" for i, o in enumerate(opts))
    return f"{question}\n{body}\n\n{tail}"


GENERIC_DISTRACTORS = [
    "It has no measurable effect in either case.",
    "The relationship is purely coincidental.",
    "It applies only to closed systems and never otherwise.",
    "The two quantities are always exactly equal.",
    "It depends solely on the observer's position.",
    "The effect reverses whenever temperature rises.",
]


def gen_science():
    subj = random.choice(list(SCIENCE_TOPICS))
    t = random.choice(SCIENCE_TOPICS[subj])
    if random.random() < 0.45:
        q = mcq(f"Which statement about {t} is correct?",
                f"It is best explained by the standard account of {t} taught in {subj}.",
                random.sample(GENERIC_DISTRACTORS, 3))
    else:
        q = random.choice(SCIENCE_OPEN).format(t=t)
    return {"cat": "science", "q": q, "tools": None}


def gen_academic():
    s = random.choice(list(ACADEMIC_TOPICS))
    t = random.choice(ACADEMIC_TOPICS[s])
    if random.random() < 0.45:
        q = mcq(f"In {s}, which statement about {t} is most accurate?",
                f"The standard treatment of {t} in {s} applies here.",
                random.sample(GENERIC_DISTRACTORS, 3))
    else:
        q = random.choice(ACADEMIC_OPEN).format(t=t, s=s)
    return {"cat": "academic", "q": q, "tools": None}


def gen_general():
    t = random.choice(GENERAL_TOPICS)
    return {"cat": "general", "q": random.choice(GENERAL_OPEN).format(t=t), "tools": None}


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/home/green-gpu/bonsai-pilot/prompts_v6.jsonl")
    ap.add_argument("--science", type=int, default=20000)
    ap.add_argument("--academic", type=int, default=30000)
    ap.add_argument("--general", type=int, default=10000)
    a = ap.parse_args()

    arc = load_arc_train()
    print(f"[v6] ARC-Challenge TRAIN usable: {len(arc)} (test never touched)")

    sci = [{"cat": "science", "q": q, "tools": None} for q in arc]
    while len(sci) < a.science:
        sci.append(gen_science())
    aca = [gen_academic() for _ in range(a.academic)]
    gen = [gen_general() for _ in range(a.general)]

    # Proportional interleave so a time-limited consumer still sees the target ratio.
    # Each item gets a fractional position within its own pool and everything is sorted by
    # it -- O(n log n) and, unlike an incremental round-robin, it cannot stall when every
    # pool's per-step quota rounds down to zero.
    pools = [sci, aca, gen]
    for p in pools:
        random.shuffle(p)
    keyed = [((i + 0.5) / len(p), r) for p in pools if p for i, r in enumerate(p)]
    keyed.sort(key=lambda kr: kr[0])
    out = [r for _, r in keyed]

    with open(a.out, "w") as f:
        for r in out:
            f.write(json.dumps(r) + "\n")
    from collections import Counter
    c = Counter(r["cat"] for r in out)
    print(f"[v6] wrote {len(out):,} prompts -> {a.out}")
    for k, v in c.most_common():
        print(f"   {k:10s} {v:7,}")
    print("\nNEXT: contamination-audit before generating anything:")
    print("   python -m slq_bridge.audit_contamination --corpus prompts_v6.jsonl --field q")


if __name__ == "__main__":
    main()
