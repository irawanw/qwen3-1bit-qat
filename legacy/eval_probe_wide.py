"""Wider 49-prompt tracking benchmark (~12-13 per category: code / reasoning /
tools / chat), separate from eval_probe.py.

eval_probe.py (12 prompts) stays wired into full_train.py's live periodic
sampler -- kept small on purpose so it doesn't slow the training loop down.
This wider version is for on-demand deeper checks via eval_track.py only; it
never touches the training GPU or the training loop's cadence.

Reasoning uses GSM8K TEST split (held out, never in the corpus, which only
used GSM8K train) so it's a genuine held-out signal, not memorization.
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

PROMPTS = [
    # ---- code (12, loose keyword check) ----
    {"cat": "code", "q": "Write a Python function that checks if a string is a palindrome.", "check": "kw", "expect": ["def "]},
    {"cat": "code", "q": "Write a SQL query that counts the number of rows in a table named orders.", "check": "kw", "expect": ["select", "count"]},
    {"cat": "code", "q": "Write a JavaScript function that finds the largest number in an array.", "check": "kw", "expect": ["function"]},
    {"cat": "code", "q": "Write a Python function that reverses a string.", "check": "kw", "expect": ["def "]},
    {"cat": "code", "q": "Write a Python function that returns the nth Fibonacci number.", "check": "kw", "expect": ["def "]},
    {"cat": "code", "q": "Write a SQL query that joins a customers table and an orders table on customer_id.", "check": "kw", "expect": ["select", "join"]},
    {"cat": "code", "q": "Write a JavaScript function that sorts an array of numbers in ascending order.", "check": "kw", "expect": ["function"]},
    {"cat": "code", "q": "Write a Python function that checks if a number is prime.", "check": "kw", "expect": ["def "]},
    {"cat": "code", "q": "Write a Java class named Person with a name field and a getName method.", "check": "kw", "expect": ["class"]},
    {"cat": "code", "q": "Write a C++ function that computes the factorial of an integer.", "check": "kw", "expect": ["return"]},
    {"cat": "code", "q": "Write a Go function that sums the elements of a slice of ints.", "check": "kw", "expect": ["func "]},
    {"cat": "code", "q": "Write a Bash command that lists all .txt files in the current directory.", "check": "kw", "expect": ["ls"]},

    # ---- reasoning (12: 6 held-out GSM8K test + 6 logic, number/kw check) ----
    _gsm8k_item(5),
    _gsm8k_item(10),
    _gsm8k_item(15),
    _gsm8k_item(20),
    _gsm8k_item(25),
    _gsm8k_item(30),
    {"cat": "reasoning", "q": "Maya is shorter than Leo. Leo is shorter than Noah. Who is the tallest?\nAnswer with just the name.", "check": "kw", "expect": ["noah"]},
    {"cat": "reasoning", "q": "Alice has more apples than Bob. Bob has more apples than Carol. Who has the fewest apples?\nAnswer with just the name.", "check": "kw", "expect": ["carol"]},
    {"cat": "reasoning", "q": "All cats are animals. Tom is a cat. Is Tom an animal?\nAnswer yes or no.", "check": "kw", "expect": ["yes"]},
    {"cat": "reasoning", "q": "It is warmer in July than in January in the Northern Hemisphere.\nAnswer True or False.", "check": "kw", "expect": ["true"]},
    {"cat": "reasoning", "q": "A train leaves at 3pm and arrives at 5pm. How many hours did the trip take?\nAnswer with just the number.", "check": "number", "expect": "2"},
    {"cat": "reasoning", "q": "If today is Wednesday, what day of the week will it be in 3 days?\nAnswer with just the day name.", "check": "kw", "expect": ["saturday"]},

    # ---- tools (12, checks for correctly-formatted tool_call with right function) ----
    {"cat": "tools", "q": "What's the weather like in Berlin?", "check": "tool", "expect": "get_weather",
     "tools": [{"type":"function","function":{"name":"get_weather","description":"Get the current weather for a location.",
        "parameters":{"type":"object","properties":{"location":{"type":"string"}},"required":["location"]}}}]},
    {"cat": "tools", "q": "Can you calculate 18 times 7?", "check": "tool", "expect": "calculator",
     "tools": [{"type":"function","function":{"name":"calculator","description":"Evaluate a mathematical expression.",
        "parameters":{"type":"object","properties":{"expression":{"type":"string"}},"required":["expression"]}}}]},
    {"cat": "tools", "q": "What does the word 'ephemeral' mean?", "check": "tool", "expect": "lookup_definition",
     "tools": [{"type":"function","function":{"name":"lookup_definition","description":"Look up the dictionary definition of a word.",
        "parameters":{"type":"object","properties":{"word":{"type":"string"}},"required":["word"]}}}]},
    {"cat": "tools", "q": "Can you search the web for the latest news about electric cars?", "check": "tool", "expect": "search_web",
     "tools": [{"type":"function","function":{"name":"search_web","description":"Search the web for a query.",
        "parameters":{"type":"object","properties":{"query":{"type":"string"}},"required":["query"]}}}]},
    {"cat": "tools", "q": "What time is it right now in Tokyo?", "check": "tool", "expect": "get_time",
     "tools": [{"type":"function","function":{"name":"get_time","description":"Get the current time in a timezone or city.",
        "parameters":{"type":"object","properties":{"location":{"type":"string"}},"required":["location"]}}}]},
    {"cat": "tools", "q": "Convert 100 US dollars to euros.", "check": "tool", "expect": "convert_currency",
     "tools": [{"type":"function","function":{"name":"convert_currency","description":"Convert an amount from one currency to another.",
        "parameters":{"type":"object","properties":{"amount":{"type":"number"},"from":{"type":"string"},"to":{"type":"string"}},"required":["amount","from","to"]}}}]},
    {"cat": "tools", "q": "What's the current stock price of Apple?", "check": "tool", "expect": "get_stock_price",
     "tools": [{"type":"function","function":{"name":"get_stock_price","description":"Get the current stock price for a ticker symbol.",
        "parameters":{"type":"object","properties":{"ticker":{"type":"string"}},"required":["ticker"]}}}]},
    {"cat": "tools", "q": "Translate 'good morning' into French.", "check": "tool", "expect": "translate_text",
     "tools": [{"type":"function","function":{"name":"translate_text","description":"Translate text into a target language.",
        "parameters":{"type":"object","properties":{"text":{"type":"string"},"target_language":{"type":"string"}},"required":["text","target_language"]}}}]},
    {"cat": "tools", "q": "Remind me to call the dentist tomorrow at 9am.", "check": "tool", "expect": "set_reminder",
     "tools": [{"type":"function","function":{"name":"set_reminder","description":"Set a reminder for a given time.",
        "parameters":{"type":"object","properties":{"text":{"type":"string"},"time":{"type":"string"}},"required":["text","time"]}}}]},
    {"cat": "tools", "q": "How do I get directions from the airport to downtown?", "check": "tool", "expect": "get_directions",
     "tools": [{"type":"function","function":{"name":"get_directions","description":"Get directions between two locations.",
        "parameters":{"type":"object","properties":{"origin":{"type":"string"},"destination":{"type":"string"}},"required":["origin","destination"]}}}]},
    {"cat": "tools", "q": "Convert 10 miles into kilometers.", "check": "tool", "expect": "unit_convert",
     "tools": [{"type":"function","function":{"name":"unit_convert","description":"Convert a value between units.",
        "parameters":{"type":"object","properties":{"value":{"type":"number"},"from_unit":{"type":"string"},"to_unit":{"type":"string"}},"required":["value","from_unit","to_unit"]}}}]},
    {"cat": "tools", "q": "What are today's top news headlines?", "check": "tool", "expect": "get_news_headlines",
     "tools": [{"type":"function","function":{"name":"get_news_headlines","description":"Get the top news headlines.",
        "parameters":{"type":"object","properties":{"category":{"type":"string"}},"required":[]}}}]},

    # ---- chat (13, open-ended, no auto-score) ----
    {"cat": "chat", "q": "Can you explain how the internet works to a beginner?", "check": None},
    {"cat": "chat", "q": "What's the difference between a list and a tuple in Python?", "check": None},
    {"cat": "chat", "q": "Can you recommend a good way to start learning to cook?", "check": None},
    {"cat": "chat", "q": "What's a good strategy for saving money each month?", "check": None},
    {"cat": "chat", "q": "Can you explain photosynthesis in simple terms?", "check": None},
    {"cat": "chat", "q": "What are some tips for staying focused while working from home?", "check": None},
    {"cat": "chat", "q": "Can you explain the difference between weather and climate?", "check": None},
    {"cat": "chat", "q": "What's a good way to start learning a new language?", "check": None},
    {"cat": "chat", "q": "Can you explain what a black hole is?", "check": None},
    {"cat": "chat", "q": "What are some good habits for better sleep?", "check": None},
    {"cat": "chat", "q": "Can you explain the difference between a virus and bacteria?", "check": None},
    {"cat": "chat", "q": "What's a simple way to start budgeting for the first time?", "check": None},
    {"cat": "chat", "q": "Can you explain how vaccines work?", "check": None},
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
