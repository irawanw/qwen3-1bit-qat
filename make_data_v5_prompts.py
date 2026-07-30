"""Prompt pool for teacher self-distillation (corpus v5) -- fixes the v4 collapse
(96% arithmetic/GSM8K, 0% chat/summarization, 0.07% code). Instead of hand-written
correct-by-construction answers, we generate PROMPTS ONLY here; the FP16 teacher
(Qwen3-1.7B) generates its own answers at train time via teacher_selfdistill.py,
guaranteeing every answer matches what the KL-distillation target already is
(no CE-vs-KL fight like the earlier think-block bug).

Category weights (user-specified): code 35%, reasoning 30%, tools 15%, chat-qa 20%.
Reasoning uses GSM8K TRAIN questions only (never test) to keep bench/gsm8k_test.jsonl
a clean held-out eval set.

Output: prompts_v5.jsonl, one {"cat", "q", "tools"} per line, proportionally
interleaved (weighted round-robin) so a time-limited consumer that stops partway
still saw roughly the target category ratio.
"""
import json, random
random.seed(20260719)

NAMES = ["Alex","Jordan","Sam","Taylor","Morgan","Casey","Riley","Jamie","Avery","Quinn",
         "Priya","Wei","Fatima","Diego","Elena","Noah","Mia","Liam","Sara","Kenji",
         "Omar","Grace","Lucas","Ana","Ivan","Hana","Yusuf","Nina","Carlos","Aisha",
         "Peter","Sofia","Ravi","Chloe","Mateo","Zara","Felix","Amara","Leo","Ingrid",
         "Hiro","Maya","Victor","Layla","Oscar","Nadia","Dmitri","Rosa","Kwame","Elif"]
CITIES = ["Paris","Tokyo","London","New York","Berlin","Cairo","Nairobi","Sydney","Toronto",
          "Mumbai","Seoul","Mexico City","Lagos","Jakarta","Rome","Vancouver","Dubai","Oslo",
          "Madrid","Amsterdam","Bangkok","Buenos Aires","Istanbul","Singapore","Vienna","Warsaw",
          "Lisbon","Athens","Dublin","Helsinki","Prague","Budapest","Nairobi","Manila","Hanoi",
          "Santiago","Lima","Bogota","Accra","Casablanca","Kuala Lumpur","Auckland","Wellington"]

# =========================== CODE (35%) ===========================
CODE_TASKS = [
    "reverses a string","checks if a number is prime","finds the maximum value in a list",
    "removes duplicates from a list","counts the number of vowels in a string",
    "checks if a string is a palindrome","computes the factorial of a number",
    "finds the Fibonacci sequence up to n terms","sorts a list of numbers in ascending order",
    "merges two sorted lists","finds the greatest common divisor of two numbers",
    "converts Celsius to Fahrenheit","checks if a list is sorted","flattens a nested list",
    "counts word frequency in a string","finds all pairs in a list that sum to a target value",
    "implements binary search on a sorted list","implements a stack using a list",
    "implements a queue using two stacks","checks if two strings are anagrams",
    "computes the sum of digits of a number","finds the longest word in a sentence",
    "removes whitespace from a string","capitalizes the first letter of each word",
    "generates a list of prime numbers up to n","computes the power of a number without using the built-in operator",
    "finds the second largest number in a list","rotates a list by k positions",
    "checks if a number is a perfect square","converts a decimal number to binary",
    "converts a binary string to decimal","validates an email address format",
    "finds the intersection of two lists","finds the union of two lists",
    "computes the average of a list of numbers","checks if a year is a leap year",
    "implements bubble sort","implements quicksort","implements merge sort",
    "finds the median of a list of numbers","counts the occurrences of each character in a string",
    "reverses the words in a sentence","checks for balanced parentheses in a string",
    "implements a simple linked list","implements a binary search tree insert operation",
    "performs a depth-first traversal of a graph","performs a breadth-first traversal of a graph",
    "computes the nth Fibonacci number using memoization","finds all permutations of a string",
    "finds all subsets of a set","implements a simple calculator that supports +, -, *, /",
    "converts a list of tuples into a dictionary","merges two dictionaries",
    "removes a key from a dictionary safely","parses a JSON string into an object",
    "serializes an object to a JSON string","generates a random password of a given length",
    "shuffles a list randomly","computes the Euclidean distance between two points",
    "computes the area of a circle given its radius","computes the area of a triangle given its base and height",
    "finds the smallest missing positive integer in a list","checks if a linked list has a cycle",
    "reverses a linked list","finds the middle element of a linked list",
    "implements an LRU cache","deep clones a nested object","flattens a nested object",
    "validates a URL format","extracts all email addresses from a string using regex",
    "extracts all numbers from a string using regex","checks if a string contains only digits",
    "checks if a string is a valid IPv4 address","converts a string to title case",
    "computes the edit distance between two strings","finds the longest common prefix among a list of strings",
    "finds the longest common subsequence of two strings","counts the number of set bits in an integer",
    "checks if a number is a power of two","generates the first n rows of Pascal's triangle",
    "computes the dot product of two vectors","implements matrix multiplication",
    "transposes a matrix","rotates a matrix 90 degrees clockwise","checks if a matrix is symmetric",
    "finds duplicate elements in a list","computes a running total of a list",
    "groups a list of numbers into even and odd","validates whether brackets in an expression are balanced",
    "converts a list of dicts into a CSV-formatted string","finds the mode of a list of numbers",
]
LANGS = (["Python"]*4 + ["JavaScript"]*3 + ["SQL"]*1 + ["Java"]*1 + ["C++"]*1 +
         ["Go"]*1 + ["TypeScript"]*1 + ["PHP"]*1 + ["Rust"]*1 + ["Bash"]*1)
CODE_TEMPLATES = [
    "Write a {lang} function that {task}.",
    "Implement a {lang} function to {task}.",
    "Write a short {lang} program that {task}.",
    "Can you write {lang} code that {task}?",
    "I need a {lang} function that {task} -- can you write it?",
    "Write a {lang} function that {task}, with brief comments explaining the logic.",
]
CODE_QUALIFIERS = [None, None, None, "using recursion", "without using built-in helper functions",
                    "that runs in O(n) time", "and include a usage example", "for a list of up to 1000 elements"]
SQL_TASKS = [
    "selects all customers from a table named customers who live in a given city",
    "finds the second highest salary in an employees table",
    "counts the number of orders per customer in an orders table",
    "joins a users table and an orders table to list each user's total spend",
    "finds duplicate email addresses in a users table",
    "selects the top 5 products by sales from a products table",
    "updates a status column to 'shipped' for orders older than 7 days",
    "deletes rows from a logs table older than 30 days",
    "computes the average order value grouped by month",
    "finds customers who have never placed an order",
]

def gen_code():
    if random.random() < 0.12:
        q = f"Write a SQL query that {random.choice(SQL_TASKS)}."
        if random.random() < 0.3:
            q += f" (table has about {random.randint(100,999999)} rows)"
        return {"cat": "code", "q": q, "tools": None}
    lang = random.choice(LANGS)
    task = random.choice(CODE_TASKS)
    tmpl = random.choice(CODE_TEMPLATES)
    q = tmpl.format(lang=lang, task=task)
    qual = random.choice(CODE_QUALIFIERS)
    if qual:
        q = q.rstrip(".") + f", {qual}."
    if random.random() < 0.35:
        n = random.randint(3, 9)
        example = [random.randint(-50, 200) for _ in range(n)]
        q += f" For example, it might be called on {example}."
    return {"cat": "code", "q": q, "tools": None}

# =========================== REASONING (30%) ===========================
def _op(): return random.randint(2, 500)

def gen_percent_problem():
    total = random.choice([20,25,40,50,60,80,100,120,150,200,250,400,500])
    pct = random.choice([5,10,12,15,20,25,30,40,50,60,75])
    q = f"What is {pct}% of {total}?"
    return q

def gen_ratio_problem():
    a, b, total = random.randint(2,9), random.randint(2,9), random.choice([30,45,60,90,120,150])
    q = f"A recipe uses a ratio of {a}:{b} for flour to sugar. If you use {total} cups of flour, how many cups of sugar are needed (keeping the same ratio)?"
    return q

def gen_rate_problem():
    speed = random.choice([30,40,50,60,70,80,90])
    hours = random.choice([2,3,4,5,6])
    q = f"A car travels at {speed} miles per hour for {hours} hours. How far does it travel in total?"
    return q

def gen_geometry_problem():
    kind = random.choice(["rectangle_area","triangle_area","circle_circumference","rectangle_perimeter"])
    if kind == "rectangle_area":
        w, h = random.randint(2,50), random.randint(2,50)
        return f"What is the area of a rectangle with width {w} and height {h}?"
    if kind == "triangle_area":
        b, h = random.randint(2,50), random.randint(2,50)
        return f"What is the area of a triangle with base {b} and height {h}?"
    if kind == "rectangle_perimeter":
        w, h = random.randint(2,50), random.randint(2,50)
        return f"What is the perimeter of a rectangle with width {w} and height {h}?"
    r = random.randint(1,30)
    return f"What is the circumference of a circle with radius {r}? Use pi ≈ 3.14."

def gen_sequence_problem():
    start, step = random.randint(1,10), random.randint(2,9)
    n = random.randint(4,7)
    seq = [start + i*step for i in range(n)]
    q = f"What is the next number in this sequence: {', '.join(map(str, seq))}, ...?"
    return q

def gen_comparison_chain():
    a, b, c = random.sample(NAMES, 3)
    attr = random.choice(["taller than", "older than", "faster than", "heavier than", "richer than"])
    superlative = {"taller than":"tallest","older than":"oldest","faster than":"fastest",
                   "heavier than":"heaviest","richer than":"richest"}[attr]
    q = f"{a} is {attr} {b}. {b} is {attr} {c}. Who is the {superlative}?"
    return q

def gen_logic_puzzle():
    kind = random.randint(0, 3)
    a, b, c = random.sample(NAMES, 3)
    if kind == 0:
        return f"{a} always tells the truth. {a} says '{b} is lying.' Is {b} telling the truth or lying?"
    if kind == 1:
        colors = random.sample(["red","blue","green","yellow","purple"], 3)
        return (f"There are three boxes: {colors[0]}, {colors[1]}, and {colors[2]}. The {colors[0]} box is heavier "
                f"than the {colors[1]} box. The {colors[2]} box is lighter than the {colors[1]} box. Which box is the heaviest?")
    if kind == 2:
        return f"All {random.choice(['cats','dogs','birds'])} are animals. {a} owns a {random.choice(['cat','dog','bird'])} named Rex. Is Rex an animal?"
    n1, n2 = random.randint(10,100), random.randint(10,100)
    return f"{a} has more money than {b}. {b} has more money than {c}. Does {a} have more money than {c}?"

REASONING_GENS = [gen_percent_problem, gen_ratio_problem, gen_rate_problem, gen_geometry_problem,
                  gen_sequence_problem, gen_comparison_chain, gen_logic_puzzle]

def _gsm8k_train_questions(path="/home/green-gpu/bonsai-pilot/bench/gsm8k_train.jsonl"):
    qs = []
    with open(path) as f:
        for line in f:
            ex = json.loads(line)
            qs.append(ex["question"].strip())
    return qs

_GSM8K_Q = None
def gen_reasoning():
    global _GSM8K_Q
    # GSM8K train is hard-capped at 7473 unique questions -- keep it a minority
    # share so the (much larger) synthetic generators supply most of the volume.
    if random.random() < 0.15:
        if _GSM8K_Q is None:
            _GSM8K_Q = _gsm8k_train_questions()
        q = random.choice(_GSM8K_Q) + "\nSolve step by step and end with 'The answer is <number>.'"
        return {"cat": "reasoning", "q": q, "tools": None}
    gen = random.choice(REASONING_GENS)
    q = gen()
    if gen in (gen_percent_problem, gen_ratio_problem, gen_rate_problem, gen_geometry_problem, gen_sequence_problem):
        q += " Solve step by step and end with 'The answer is <number>.'"
    return {"cat": "reasoning", "q": q, "tools": None}

# =========================== TOOLS (15%) ===========================
TOOL_SCHEMAS = {
    "get_weather": {"type":"function","function":{"name":"get_weather","description":"Get the current weather for a location.",
        "parameters":{"type":"object","properties":{"location":{"type":"string","description":"City name"}},"required":["location"]}}},
    "calculator": {"type":"function","function":{"name":"calculator","description":"Evaluate a mathematical expression.",
        "parameters":{"type":"object","properties":{"expression":{"type":"string","description":"Math expression, e.g. '2+2'"}},"required":["expression"]}}},
    "search_web": {"type":"function","function":{"name":"search_web","description":"Search the web for information.",
        "parameters":{"type":"object","properties":{"query":{"type":"string"}},"required":["query"]}}},
    "get_time": {"type":"function","function":{"name":"get_time","description":"Get the current time in a timezone.",
        "parameters":{"type":"object","properties":{"timezone":{"type":"string","description":"e.g. 'America/New_York'"}},"required":["timezone"]}}},
    "send_email": {"type":"function","function":{"name":"send_email","description":"Send an email.",
        "parameters":{"type":"object","properties":{"to":{"type":"string"},"subject":{"type":"string"},"body":{"type":"string"}},"required":["to","subject","body"]}}},
    "create_calendar_event": {"type":"function","function":{"name":"create_calendar_event","description":"Create a calendar event.",
        "parameters":{"type":"object","properties":{"title":{"type":"string"},"date":{"type":"string"},"time":{"type":"string"}},"required":["title","date","time"]}}},
    "convert_currency": {"type":"function","function":{"name":"convert_currency","description":"Convert an amount from one currency to another.",
        "parameters":{"type":"object","properties":{"amount":{"type":"number"},"from_currency":{"type":"string"},"to_currency":{"type":"string"}},"required":["amount","from_currency","to_currency"]}}},
    "lookup_definition": {"type":"function","function":{"name":"lookup_definition","description":"Look up the dictionary definition of a word.",
        "parameters":{"type":"object","properties":{"word":{"type":"string"}},"required":["word"]}}},
    "get_stock_price": {"type":"function","function":{"name":"get_stock_price","description":"Get the current stock price for a ticker symbol.",
        "parameters":{"type":"object","properties":{"ticker":{"type":"string"}},"required":["ticker"]}}},
    "translate_text": {"type":"function","function":{"name":"translate_text","description":"Translate text into a target language.",
        "parameters":{"type":"object","properties":{"text":{"type":"string"},"target_language":{"type":"string"}},"required":["text","target_language"]}}},
    "set_reminder": {"type":"function","function":{"name":"set_reminder","description":"Set a reminder.",
        "parameters":{"type":"object","properties":{"text":{"type":"string"},"datetime":{"type":"string"}},"required":["text","datetime"]}}},
    "get_directions": {"type":"function","function":{"name":"get_directions","description":"Get directions between two locations.",
        "parameters":{"type":"object","properties":{"origin":{"type":"string"},"destination":{"type":"string"}},"required":["origin","destination"]}}},
    "check_flight_status": {"type":"function","function":{"name":"check_flight_status","description":"Check the status of a flight.",
        "parameters":{"type":"object","properties":{"flight_number":{"type":"string"}},"required":["flight_number"]}}},
    "get_news_headlines": {"type":"function","function":{"name":"get_news_headlines","description":"Get top news headlines for a topic.",
        "parameters":{"type":"object","properties":{"topic":{"type":"string"}},"required":["topic"]}}},
    "unit_convert": {"type":"function","function":{"name":"unit_convert","description":"Convert a value between units.",
        "parameters":{"type":"object","properties":{"value":{"type":"number"},"from_unit":{"type":"string"},"to_unit":{"type":"string"}},"required":["value","from_unit","to_unit"]}}},
}
TOOL_QUERIES = {
    "get_weather": ["What's the weather like in {city}?", "Is it going to rain in {city} today?", "Can you check the weather in {city} for me?"],
    "calculator": ["What is {a} times {b} plus {c}?", "Can you calculate ({a} + {b}) * {c} for me?", "What's {a} squared minus {b}?"],
    "search_web": ["Can you look up the latest news about {topic}?", "Search the web for information about {topic}.", "I need to find out more about {topic}, can you search for it?"],
    "get_time": ["What time is it in {city} right now?", "Can you tell me the current time in {city}?"],
    "send_email": ["Can you send an email to {name}@example.com about the {topic} meeting?", "Please email {name} to reschedule our call about {topic}."],
    "create_calendar_event": ["Can you schedule a meeting about {topic} for next Tuesday at 3pm?", "Add an event to my calendar for {topic} on Friday morning."],
    "convert_currency": ["How much is 100 US dollars in euros?", "Can you convert 50 pounds to Japanese yen?"],
    "lookup_definition": ["What does the word '{word}' mean?", "Can you look up the definition of '{word}'?"],
    "get_stock_price": ["What's the current stock price of {ticker}?", "Can you check how {ticker} stock is doing today?"],
    "translate_text": ["Can you translate 'good morning' into {lang}?", "How do you say 'thank you very much' in {lang}?"],
    "set_reminder": ["Remind me to call {name} tomorrow at 9am.", "Can you set a reminder for the {topic} deadline on Friday?"],
    "get_directions": ["How do I get from {city} to {city2}?", "Can you give me directions from my hotel to the airport in {city}?"],
    "check_flight_status": ["Can you check the status of flight {flight}?", "Is flight {flight} on time?"],
    "get_news_headlines": ["What are today's top headlines about {topic}?", "Can you show me the latest news on {topic}?"],
    "unit_convert": ["How many kilometers is 50 miles?", "Can you convert 10 pounds to kilograms?"],
}
WORDS = ["ephemeral","resilient","ambiguous","meticulous","candid","pragmatic","novel","obsolete","robust","subtle"]
TOPICS = ["renewable energy","artificial intelligence","the stock market","climate change","space exploration",
          "electric vehicles","cybersecurity","the local elections","a new smartphone release","global trade"]

def gen_tools():
    name = random.choice(list(TOOL_SCHEMAS.keys()))
    q_tmpl = random.choice(TOOL_QUERIES[name])
    q = q_tmpl.format(city=random.choice(CITIES), city2=random.choice(CITIES), topic=random.choice(TOPICS),
                       name=random.choice(NAMES), word=random.choice(WORDS), ticker=random.choice(["AAPL","GOOG","TSLA","MSFT","AMZN"]),
                       lang=random.choice(["French","Spanish","Japanese","German","Mandarin"]),
                       flight=f"{random.choice(['AA','UA','DL','BA'])}{random.randint(100,999)}",
                       a=random.randint(2,99), b=random.randint(2,99), c=random.randint(2,99))
    # include 1-2 distractor tools sometimes, to teach tool *selection*
    tool_list = [TOOL_SCHEMAS[name]]
    others = [k for k in TOOL_SCHEMAS if k != name]
    if random.random() < 0.4:
        tool_list.append(TOOL_SCHEMAS[random.choice(others)])
    if random.random() < 0.15:
        tool_list.append(TOOL_SCHEMAS[random.choice(others)])
    random.shuffle(tool_list)
    if random.random() < 0.25:
        q = random.choice(["", "Please help with this: ", "Quick question -- "]) + q
    return {"cat": "tools", "q": q, "tools": tool_list}

# =========================== CHAT-QA (20%) ===========================
CHAT_GREETINGS = ["Hi, how are you?", "Hello! What's up?", "Good morning, how's it going?",
                   "Hey there!", "Thanks so much for your help!", "Nice to meet you.",
                   "Good evening!", "How's your day going?", "Hope you're doing well today.",
                   "Long time no chat, how have you been?", "Hi there, got a minute?",
                   "Good to see you!", "What's new with you?", "How's everything going?"]
CONCEPTS = ["photosynthesis","gravity","how vaccines work","inflation","blockchain","machine learning",
            "democracy","supply and demand","climate change","how the internet works","compound interest",
            "evolution","how vaccines are tested","plate tectonics","the water cycle","how airplanes fly",
            "how the immune system works","renewable energy","how memory works","black holes",
            "quantum computing","how batteries work","the stock market","how GPS works","natural selection",
            "how vaccines create immunity","cryptocurrency","how the human heart works","how volcanoes form",
            "how earthquakes happen","how the seasons change","how antibiotics work","how solar panels work",
            "how the brain processes language","how satellites stay in orbit","how 3D printing works",
            "how noise-canceling headphones work","how vaccines are manufactured","how credit scores work",
            "how search engines rank results","how streaming video works","how Wi-Fi works",
            "how electric cars work","how the immune system fights infections","how glaciers form",
            "how tides work","how rainbows form","how sound travels","how muscles grow",
            "how the ozone layer protects us","how recycling works","how nuclear power plants work"]
HOWTO = ["how to bake bread","how to start a vegetable garden","how to change a flat tire","how to write a resume",
         "how to learn a new language","how to meditate","how to save money each month","how to improve my sleep",
         "how to give a good presentation","how to train for a 5k run","how to make a budget","how to negotiate a salary",
         "how to brew coffee at home","how to declutter a small apartment","how to start journaling",
         "how to improve my public speaking","how to plan a road trip","how to start investing",
         "how to build a morning routine","how to reduce screen time","how to host a dinner party",
         "how to write a cover letter","how to learn to cook","how to start running",
         "how to organize my email inbox","how to improve my memory","how to be more productive at work",
         "how to plan a birthday party","how to grow herbs indoors","how to fix a leaky faucet",
         "how to prepare for a job interview","how to start a small business","how to make a good first impression",
         "how to reduce stress","how to build good study habits","how to plan a weekly meal prep"]
FACT_TEMPLATES = ["What is the capital of {c}?", "What language is mostly spoken in {c}?",
                   "What is {c} best known for?", "What is a famous landmark in {c}?",
                   "What is the currency used in {c}?"]
FACTS_STATIC = ["What is the tallest mountain in the world?","Who painted the Mona Lisa?",
         "What is the largest planet in our solar system?","What year did World War II end?","What is the speed of light?",
         "Who invented the telephone?","What is the longest river in the world?","How many bones are in the human body?",
         "What is the smallest country in the world?","Who wrote Romeo and Juliet?","What is the largest ocean on Earth?",
         "What is the boiling point of water in Celsius?","Who was the first person to walk on the Moon?",
         "What is the chemical symbol for gold?","What is the largest desert in the world?",
         "How many continents are there on Earth?","What is the fastest land animal?",
         "What is the largest mammal on Earth?","Who developed the theory of relativity?",
         "What is the freezing point of water in Fahrenheit?"]
COMPARE = [("a list","a tuple"),("Python","JavaScript"),("weather","climate"),("a virus","a bacterium"),
           ("a stock","a bond"),("a crocodile","an alligator"),("HTTP","HTTPS"),("RAM","storage"),
           ("a hurricane","a typhoon"),("a frog","a toad"),("a meteor","a meteorite"),("Wi-Fi","Bluetooth"),
           ("a debit card","a credit card"),("weather forecasting","climate modeling"),("a sedan","an SUV"),
           ("machine learning","artificial intelligence"),("a vitamin","a mineral"),("renting","buying a home"),
           ("a manager","a leader"),("introverts","extroverts")]
GENERIC_TEMPLATES = ["What are the pros and cons of {t}?", "Can you give me three tips about {t}?",
                      "What's a common misconception about {t}?", "What should a beginner know about {t}?",
                      "How has {t} changed in recent years?", "Can you write a short paragraph about {t}?",
                      "What's a good way to get started with {t}?", "Why is {t} important?",
                      "Can you give me a simple example related to {t}?", "What are some interesting facts about {t}?",
                      "What's the biggest challenge people face with {t}?", "How do experts approach {t}?",
                      "What's a beginner mistake to avoid with {t}?", "Can you compare the old and new approaches to {t}?",
                      "What resources would you recommend for learning about {t}?", "What's the future of {t} likely to look like?",
                      "How do I know if I'm ready to try {t}?", "What questions should I ask before getting into {t}?",
                      "Can you give a step-by-step overview of {t}?", "What's something surprising about {t}?"]
GENERAL_TOPICS = ["renewable energy","artificial intelligence","the stock market","climate change","space exploration",
          "electric vehicles","cybersecurity","local elections","new smartphone releases","global trade",
          "remote work","mental health","personal finance","healthy eating","urban gardening","minimalism",
          "online privacy","freelancing","time management","public speaking","home cooking","hiking",
          "photography","learning a musical instrument","yoga","sustainable fashion","video games",
          "board games","gardening","interior design","travel on a budget","meal planning","running",
          "cycling","swimming","reading habits","creative writing","volunteering","networking",
          "career changes","starting a side business","negotiation skills","public transportation",
          "electric bikes","home automation","3D printing","genealogy research","bird watching",
          "astronomy for beginners","home brewing","podcasting","woodworking","knitting","pottery",
          "rock climbing","surfing","skiing","chess","learning to code","data privacy laws",
          "solar power for homes","composting","urban planning","electric scooters","drone photography",
          "voice assistants","wearable technology","online learning platforms","language exchange apps",
          "co-working spaces","digital nomad lifestyles","meal delivery services","subscription boxes",
          "home security systems","smart thermostats","electric lawn mowers","community gardens",
          "farmers markets","plant-based diets","intermittent fasting","strength training","stretching routines",
          "sleep hygiene","cold showers","journaling apps","budgeting apps","tax preparation",
          "retirement savings","student loans","credit card rewards","insurance basics","real estate investing",
          "starting a podcast","self-publishing a book","freelance writing","graphic design basics",
          "video editing","social media marketing","email marketing","public relations","customer service skills",
          "project management","agile methodology","remote team management","workplace communication",
          "conflict resolution at work","building a personal brand","job hunting strategies",
          "salary negotiation","internship applications","networking events","mentorship programs",
          "small talk tips","active listening","emotional intelligence","setting boundaries",
          "managing anxiety","building confidence","habit formation","goal setting","procrastination",
          "decision making","critical thinking","memory techniques","speed reading","note-taking methods",
          "learning styles","childhood education","parenting tips","pet care","dog training",
          "cat behavior","aquarium fish keeping","houseplant care","seasonal allergies","first aid basics",
          "home fire safety","car maintenance","bicycle maintenance","packing for a trip",
          "finding cheap flights","hostel vs hotel travel","solo travel safety","learning to swim as an adult",
          "team sports for adults","marathon training","home workout routines","stretching before exercise"]
CHAT_MODIFIERS = [None, None, "for someone who is a complete beginner", "assuming I only have 10 minutes a day",
    "on a tight budget", "for a busy parent", "for someone living in a small apartment",
    "in a way a 10-year-old could understand", "for someone short on time", "without spending any money",
    "for a college student", "for someone who travels a lot for work", "keeping it brief",
    "for someone new to the topic", "with a couple of concrete examples"]

def _maybe_suffix(q):
    m = random.choice(CHAT_MODIFIERS)
    if not m:
        return q
    if q.rstrip().endswith("?"):
        return q.rstrip("?") + ", " + m + "?"
    return q.rstrip(".") + ". (" + m + ")"
SUMMARY_TEXTS = [
    "The water cycle describes how water moves through Earth's atmosphere, land, and oceans. Water evaporates from oceans and lakes, forms clouds, falls as rain or snow, and eventually flows back to the sea.",
    "The team met on Monday to discuss the new product launch. They reviewed the marketing plan, assigned tasks to each department, and set a deadline of three weeks from now.",
    "A young girl found a lost puppy in the park. She took it home, fed it, and put up posters around the neighborhood. Three days later, the puppy's owner saw a poster and came to pick it up.",
    "Regular exercise strengthens the heart, improves mood, and helps maintain a healthy weight. Doctors recommend at least 30 minutes of moderate activity most days of the week.",
    "To make pancakes, mix flour, eggs, milk, and a pinch of salt into a smooth batter. Pour small amounts onto a hot pan, cook until bubbles form, then flip and cook until golden.",
    "In 1969, astronauts Neil Armstrong and Buzz Aldrin became the first humans to walk on the Moon as part of NASA's Apollo 11 mission.",
    "Bees play a critical role in pollinating flowers and crops. Without bees, many plants would be unable to reproduce, disrupting food supplies worldwide.",
    "The company reported strong quarterly earnings, driven by higher sales in its overseas markets and lower manufacturing costs after a recent factory upgrade.",
    "A sudden storm knocked out power to thousands of homes overnight. Crews worked through the morning to restore electricity, and most areas were back online by noon.",
    "Learning to play a musical instrument takes consistent practice, patience, and a willingness to make mistakes along the way before improvement becomes noticeable.",
]

CHAT_MISC = ["Can you recommend a good book to read?", "Tell me a short joke.",
    "Can you help me plan my day?", "Write a short, encouraging note for a friend starting a new job.",
    "What are some good icebreaker questions for a team meeting?", "Give me three tips for staying focused while studying.",
    "Can you recommend a good movie to watch this weekend?", "Write a short poem about the ocean.",
    "What's a fun fact you can share?", "Can you suggest a fun weekend activity?",
    "Write a two-sentence bedtime story.", "What's a good gift idea for a coworker's birthday?",
    "Can you help me come up with a name for a new coffee shop?", "What's a polite way to decline a meeting invite?",
    "Can you write a short thank-you note to a mentor?", "Give me a motivational quote for a tough day.",
    "What's a good conversation starter for a first date?", "Can you suggest a healthy breakfast idea?",
    "Write a short congratulations message for a friend's graduation.", "What's a good way to apologize after a mistake at work?"]

def gen_chat():
    kind = random.random()
    if kind < 0.10:
        return {"cat": "chat", "q": random.choice(CHAT_GREETINGS), "tools": None}
    if kind < 0.25:
        c = random.choice(CONCEPTS)
        q = random.choice([f"Can you explain {c} to a beginner?", f"What is {c}?", f"How does {c} work?",
                            f"Why does {c} matter?", f"Can you break down {c} in simple terms?"])
        return {"cat": "chat", "q": _maybe_suffix(q), "tools": None}
    if kind < 0.35:
        h = random.choice(HOWTO)
        q = random.choice([f"Can you give me some tips on {h}?", f"What's a good approach to {h}?",
                            f"I'm trying to figure out {h}, any advice?"])
        return {"cat": "chat", "q": _maybe_suffix(q), "tools": None}
    if kind < 0.46:
        if random.random() < 0.6:
            f = random.choice(FACT_TEMPLATES).format(c=random.choice(CITIES))
        else:
            f = random.choice(FACTS_STATIC)
        return {"cat": "chat", "q": f, "tools": None}
    if kind < 0.55:
        a, b = random.choice(COMPARE)
        q = random.choice([f"What is the difference between {a} and {b}?", f"How do {a} and {b} compare?",
                            f"Should I choose {a} or {b}, and why?"])
        return {"cat": "chat", "q": _maybe_suffix(q), "tools": None}
    if kind < 0.63:
        t = random.choice(SUMMARY_TEXTS)
        return {"cat": "chat", "q": f"Summarize the following text in one sentence: {t}", "tools": None}
    if kind < 0.94:
        tmpl = random.choice(GENERIC_TEMPLATES)
        t = random.choice(GENERAL_TOPICS)
        return {"cat": "chat", "q": _maybe_suffix(tmpl.format(t=t)), "tools": None}
    return {"cat": "chat", "q": random.choice(CHAT_MISC), "tools": None}

# =========================== ASSEMBLE ===========================
GENS = {"code": gen_code, "reasoning": gen_reasoning, "tools": gen_tools, "chat": gen_chat}
WEIGHTS = {"code": 0.35, "reasoning": 0.30, "tools": 0.15, "chat": 0.20}

def build(total, out):
    counts = {k: int(total * w) for k, w in WEIGHTS.items()}
    pools = {}
    for cat, n in counts.items():
        seen, rows = set(), []
        tries = 0
        while len(rows) < n and tries < n * 6:
            tries += 1
            item = GENS[cat]()
            key = item["q"]
            if key in seen:
                continue
            seen.add(key); rows.append(item)
        pools[cat] = rows
        print(f"[make_v5] {cat}: {len(rows)} unique prompts", flush=True)

    # weighted round-robin interleave so a truncated prefix keeps ~target ratio
    merged = []
    acc = {k: 0.0 for k in WEIGHTS}
    idx = {k: 0 for k in WEIGHTS}
    remaining = sum(len(v) for v in pools.values())
    while remaining > 0:
        for cat, w in WEIGHTS.items():
            acc[cat] += w
            while acc[cat] >= 1.0 and idx[cat] < len(pools[cat]):
                merged.append(pools[cat][idx[cat]])
                idx[cat] += 1; acc[cat] -= 1.0; remaining -= 1
        if all(idx[c] >= len(pools[c]) for c in WEIGHTS):
            break

    with open(out, "w") as f:
        for r in merged:
            f.write(json.dumps(r) + "\n")
    print(f"[make_v5] wrote {len(merged)} total prompts -> {out}", flush=True)

if __name__ == "__main__":
    import sys
    total = int(sys.argv[1]) if len(sys.argv) > 1 else 320000
    build(total, "/home/green-gpu/bonsai-pilot/prompts_v5.jsonl")
