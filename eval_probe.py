"""Fixed 20-prompt tracking benchmark, 5 per category (code / reasoning / tools /
chat), matching the corpus category scheme so eval tracks the same buckets the
model is trained on. Same prompts every run -> comparable trend across checkpoints.
15 are auto-scored (code/reasoning/tools); 5 chat are open-ended, logged for eyeballing.

Reasoning uses GSM8K TEST split (held out, never in the corpus) so it's a genuine
held-out signal, not memorization.
"""
import json, re

GSM8K_TEST = "/home/green-gpu/bonsai-pilot/bench/gsm8k_test.jsonl"

def _gsm8k_item(idx):
    with open(GSM8K_TEST) as f:
        for i, line in enumerate(f):
            if i == idx:
                ex = json.loads(line)
                num = ex["answer"].split("####")[-1].strip().replace(",", "")
                q = ex["question"].strip() + "\nSolve step by step and end with 'The answer is <number>.'"
                return {"cat": "reasoning", "q": q, "check": "number", "expect": num}
    raise IndexError(idx)

def _tool(name, desc, props, required):
    return [{"type": "function", "function": {"name": name, "description": desc,
             "parameters": {"type": "object", "properties": props, "required": required}}}]

PROMPTS = [
    # ---- code (5, loose keyword check) ----
    {"cat": "code", "q": "Write a Python function that checks if a string is a palindrome.", "check": "kw", "expect": ["def "]},
    {"cat": "code", "q": "Write a SQL query that counts the number of rows in a table named orders.", "check": "kw", "expect": ["select", "count"]},
    {"cat": "code", "q": "Write a JavaScript function that finds the largest number in an array.", "check": "kw", "expect": ["function"]},
    {"cat": "code", "q": "Write a Python function that returns the nth Fibonacci number.", "check": "kw", "expect": ["def "]},
    {"cat": "code", "q": "Write a Python function that checks whether a number is prime.", "check": "kw", "expect": ["def "]},

    # ---- reasoning (5: 3 held-out GSM8K test + 2 logic) ----
    _gsm8k_item(10),
    _gsm8k_item(20),
    _gsm8k_item(30),
    {"cat": "reasoning", "q": "Maya is shorter than Leo. Leo is shorter than Noah. Who is the tallest?\nAnswer with just the name.", "check": "kw", "expect": ["noah"]},
    {"cat": "reasoning", "q": "Alice has more apples than Bob. Bob has more apples than Carol. Who has the fewest apples?\nAnswer with just the name.", "check": "kw", "expect": ["carol"]},

    # ---- tools (5, checks for correctly-formatted tool_call with right function name) ----
    {"cat": "tools", "q": "What's the weather like in Berlin?", "check": "tool", "expect": "get_weather",
     "tools": _tool("get_weather", "Get the current weather for a location.", {"location": {"type": "string"}}, ["location"])},
    {"cat": "tools", "q": "Can you calculate 18 times 7?", "check": "tool", "expect": "calculator",
     "tools": _tool("calculator", "Evaluate a mathematical expression.", {"expression": {"type": "string"}}, ["expression"])},
    {"cat": "tools", "q": "What does the word 'ephemeral' mean?", "check": "tool", "expect": "lookup_definition",
     "tools": _tool("lookup_definition", "Look up the dictionary definition of a word.", {"word": {"type": "string"}}, ["word"])},
    {"cat": "tools", "q": "Search the web for the latest news about electric cars.", "check": "tool", "expect": "search_web",
     "tools": _tool("search_web", "Search the web for a query.", {"query": {"type": "string"}}, ["query"])},
    {"cat": "tools", "q": "Convert 100 US dollars to euros.", "check": "tool", "expect": "convert_currency",
     "tools": _tool("convert_currency", "Convert an amount between currencies.",
                    {"amount": {"type": "number"}, "from": {"type": "string"}, "to": {"type": "string"}}, ["amount", "from", "to"])},

    # ---- chat (5, open-ended, no auto-score) ----
    {"cat": "chat", "q": "Can you explain how the internet works to a beginner?", "check": None},
    {"cat": "chat", "q": "What's the difference between a list and a tuple in Python?", "check": None},
    {"cat": "chat", "q": "Can you recommend a good way to start learning to cook?", "check": None},
    {"cat": "chat", "q": "Can you explain photosynthesis in simple terms?", "check": None},
    {"cat": "chat", "q": "What's a good strategy for saving money each month?", "check": None},
]

def extract_number(text):
    nums = re.findall(r"-?\d[\d,]*\.?\d*", text.replace(",", ""))
    return nums[-1].rstrip(".") if nums else None

def score(item, answer):
    if item["check"] is None:
        return None
    low = answer.lower()
    if item["check"] == "kw":
        return any(k.lower() in low for k in item["expect"])
    if item["check"] == "number":
        got = extract_number(answer)
        try:
            return got is not None and float(got) == float(item["expect"])
        except ValueError:
            return False
    if item["check"] == "tool":
        m = re.search(r'"name"\s*:\s*"([^"]+)"', answer)
        return bool(m) and m.group(1) == item["expect"]
    return None
