"""Handcrafted distillation corpus generator.

Design principles (this is the QUESTION set; the FP16 teacher supplies the answers
via its logits, so coverage of ABILITIES matters more than raw scraped volume):
  - Every math example has a REAL computed answer (no hallucinated arithmetic).
  - Every code example is REAL, working, idiomatic code I write from knowledge.
  - Languages deliberately include PHP / JS / SQL heavily -- exactly where
    Bonsai-27B collapsed (43% vs 88% Python), which we traced to their skewed
    training corpus. We fix that at the data level.
  - Parameterized variation so the model sees the same skill in many surface forms.
Output: JSONL of {"text": ...} chat-formatted strings, ready for tokenization.
"""
import json, random, textwrap
random.seed(1234)

# ---------------------------------------------------------------- math (real answers)
def gen_arithmetic():
    a, b = random.randint(12, 999), random.randint(12, 999)
    op = random.choice(["+", "-", "*"])
    ans = {"+": a + b, "-": a - b, "*": a * b}[op]
    q = f"Compute {a} {op} {b}."
    r = f"{a} {op} {b} = {ans}."
    return q, r

def gen_wordproblem():
    price = random.randint(3, 25)
    qty = random.randint(2, 12)
    disc = random.choice([0, 10, 15, 20, 25])
    sub = price * qty
    total = sub * (100 - disc) // 100 if disc else sub
    q = (f"A shop sells notebooks at ${price} each. A customer buys {qty} of them"
         + (f" with a {disc}% discount on the total" if disc else "") + ". What do they pay?")
    steps = f"Subtotal = {price} x {qty} = {sub} dollars."
    if disc:
        steps += f" Discount = {disc}% of {sub} = {sub*disc//100}. Total = {sub} - {sub*disc//100} = {total} dollars."
    else:
        steps += f" Total = {total} dollars."
    return q, steps

def gen_percent():
    whole = random.randint(40, 400)
    pct = random.choice([5, 10, 12, 15, 20, 25, 30, 40, 50])
    ans = whole * pct / 100
    q = f"What is {pct}% of {whole}?"
    r = f"{pct}% of {whole} = {pct}/100 x {whole} = {ans:g}."
    return q, r

# ---------------------------------------------------------------- code (real, working)
def gen_python():
    kind = random.choice(["fizzbuzz", "reverse", "fib", "dedupe", "wordcount"])
    if kind == "reverse":
        q = "Write a Python function that reverses a string without using slicing."
        r = textwrap.dedent('''\
            def reverse(s: str) -> str:
                out = []
                for ch in s:
                    out.insert(0, ch)
                return "".join(out)''')
    elif kind == "fib":
        n = random.randint(6, 12)
        q = f"Write a Python function returning the first n Fibonacci numbers, and call it with n={n}."
        r = textwrap.dedent(f'''\
            def fib(n: int) -> list[int]:
                seq = [0, 1]
                while len(seq) < n:
                    seq.append(seq[-1] + seq[-2])
                return seq[:n]

            print(fib({n}))''')
    elif kind == "dedupe":
        q = "Write a Python function that removes duplicates from a list while preserving order."
        r = textwrap.dedent('''\
            def dedupe(items: list) -> list:
                seen = set()
                out = []
                for x in items:
                    if x not in seen:
                        seen.add(x)
                        out.append(x)
                return out''')
    elif kind == "wordcount":
        q = "Write a Python function that counts word frequencies in a string, returning a dict sorted by count desc."
        r = textwrap.dedent('''\
            from collections import Counter

            def word_freq(text: str) -> dict[str, int]:
                counts = Counter(text.lower().split())
                return dict(counts.most_common())''')
    else:
        q = "Write Python FizzBuzz for 1..n."
        r = textwrap.dedent('''\
            def fizzbuzz(n: int) -> None:
                for i in range(1, n + 1):
                    if i % 15 == 0:
                        print("FizzBuzz")
                    elif i % 3 == 0:
                        print("Fizz")
                    elif i % 5 == 0:
                        print("Buzz")
                    else:
                        print(i)''')
    return q, r

def gen_javascript():
    kind = random.choice(["debounce", "groupby", "fetch", "flatten"])
    if kind == "debounce":
        q = "Write a JavaScript debounce function."
        r = textwrap.dedent('''\
            function debounce(fn, wait) {
              let t;
              return function (...args) {
                clearTimeout(t);
                t = setTimeout(() => fn.apply(this, args), wait);
              };
            }''')
    elif kind == "groupby":
        q = "Write a JavaScript function that groups an array of objects by a key."
        r = textwrap.dedent('''\
            function groupBy(arr, key) {
              return arr.reduce((acc, item) => {
                const k = item[key];
                (acc[k] ??= []).push(item);
                return acc;
              }, {});
            }''')
    elif kind == "fetch":
        q = "Write an async JavaScript function that fetches JSON from a URL and handles errors."
        r = textwrap.dedent('''\
            async function getJSON(url) {
              const res = await fetch(url);
              if (!res.ok) {
                throw new Error(`HTTP ${res.status}`);
              }
              return res.json();
            }''')
    else:
        q = "Write a JavaScript function that flattens a nested array one level deep, without Array.flat."
        r = textwrap.dedent('''\
            function flattenOnce(arr) {
              return arr.reduce(
                (acc, x) => acc.concat(Array.isArray(x) ? x : [x]),
                []
              );
            }''')
    return q, r

def gen_php():
    kind = random.choice(["slug", "pdo", "array_filter", "json"])
    if kind == "slug":
        q = "Write a PHP function that converts a title string into a URL slug."
        r = textwrap.dedent('''\
            <?php
            function slugify(string $title): string {
                $slug = strtolower(trim($title));
                $slug = preg_replace('/[^a-z0-9]+/', '-', $slug);
                return trim($slug, '-');
            }''')
    elif kind == "pdo":
        q = "Write a PHP snippet that queries users by status using PDO with a prepared statement."
        r = textwrap.dedent('''\
            <?php
            $stmt = $pdo->prepare('SELECT id, name FROM users WHERE status = :status');
            $stmt->execute(['status' => $status]);
            $users = $stmt->fetchAll(PDO::FETCH_ASSOC);''')
    elif kind == "array_filter":
        q = "Write a PHP function that returns only the even numbers from an array."
        r = textwrap.dedent('''\
            <?php
            function evens(array $nums): array {
                return array_values(array_filter($nums, fn($n) => $n % 2 === 0));
            }''')
    else:
        q = "Write a PHP function that safely decodes a JSON string and returns an array, or [] on error."
        r = textwrap.dedent('''\
            <?php
            function decode_json(string $raw): array {
                $data = json_decode($raw, true);
                return is_array($data) ? $data : [];
            }''')
    return q, r

def gen_sql():
    kind = random.choice(["join", "groupby", "window", "upsert"])
    if kind == "join":
        q = "Write a SQL query listing each order's id with the customer's name."
        r = textwrap.dedent('''\
            SELECT o.id AS order_id, c.name AS customer
            FROM orders o
            JOIN customers c ON c.id = o.customer_id
            ORDER BY o.id;''')
    elif kind == "groupby":
        q = "Write a SQL query returning total revenue per product, highest first."
        r = textwrap.dedent('''\
            SELECT product_id, SUM(price * qty) AS revenue
            FROM order_items
            GROUP BY product_id
            ORDER BY revenue DESC;''')
    elif kind == "window":
        q = "Write a SQL query ranking employees by salary within each department."
        r = textwrap.dedent('''\
            SELECT name, department,
                   RANK() OVER (PARTITION BY department ORDER BY salary DESC) AS dept_rank
            FROM employees;''')
    else:
        q = "Write a PostgreSQL upsert that inserts a user or updates the email on conflict."
        r = textwrap.dedent('''\
            INSERT INTO users (id, email)
            VALUES ($1, $2)
            ON CONFLICT (id) DO UPDATE SET email = EXCLUDED.email;''')
    return q, r

def gen_cpp():
    q = "Write a C++ function that returns the maximum element of a std::vector<int>."
    r = textwrap.dedent('''\
        #include <vector>
        #include <algorithm>
        #include <stdexcept>

        int max_elem(const std::vector<int>& v) {
            if (v.empty()) throw std::invalid_argument("empty");
            return *std::max_element(v.begin(), v.end());
        }''')
    return q, r

# ---------------------------------------------------------------- prose / knowledge / instructions
FACTS = [
    ("Explain what a hash table is in two sentences.",
     "A hash table stores key-value pairs and uses a hash function to map each key to an index in an array, giving average O(1) lookup, insertion, and deletion. Collisions -- different keys mapping to the same index -- are resolved by chaining or open addressing."),
    ("What is the difference between TCP and UDP?",
     "TCP is connection-oriented and reliable: it guarantees ordered, error-checked delivery via handshakes, acknowledgements, and retransmission. UDP is connectionless and unreliable but low-latency: it sends datagrams with no ordering or delivery guarantees, which suits streaming, gaming, and DNS."),
    ("Explain what an index does in a relational database.",
     "An index is an auxiliary data structure (usually a B-tree) that lets the database find rows matching a query without scanning the whole table, turning an O(n) scan into an O(log n) lookup. The tradeoff is extra storage and slower writes, since the index must be updated on every insert, update, or delete."),
    ("What does the SOLID acronym stand for in software design?",
     "SOLID stands for Single Responsibility, Open/Closed, Liskov Substitution, Interface Segregation, and Dependency Inversion -- five object-oriented design principles that aim to make code easier to maintain and extend."),
]

def gen_fact():
    return random.choice(FACTS)

def gen_instruction():
    items = random.randint(3, 5)
    topic = random.choice(["a morning routine", "setting up a Python project",
                           "debugging a failing test", "reviewing a pull request"])
    q = f"List {items} concise steps for {topic}."
    steps = {
        "a morning routine": ["Wake at a consistent time.", "Hydrate with a glass of water.",
                              "Do ten minutes of stretching.", "Review the day's top priorities.",
                              "Eat a balanced breakfast."],
        "setting up a Python project": ["Create a virtual environment.", "Add a pyproject.toml.",
                              "Pin dependencies in a lock file.", "Set up a linter and formatter.",
                              "Write a first smoke test."],
        "debugging a failing test": ["Read the full error and stack trace.", "Reproduce it in isolation.",
                              "Add a breakpoint or print near the failure.", "Form one hypothesis and test it.",
                              "Fix, then re-run the whole suite."],
        "reviewing a pull request": ["Read the description and linked issue.", "Check the diff for correctness.",
                              "Run the code and tests locally.", "Leave specific, kind comments.",
                              "Approve or request changes clearly."],
    }[topic][:items]
    r = "\n".join(f"{i+1}. {s}" for i, s in enumerate(steps))
    return q, r

# ---------------------------------------------------------------- assembly
# weights emphasise code & the php/js/sql that Bonsai starved
GENERATORS = (
    [gen_arithmetic] * 3 + [gen_wordproblem] * 3 + [gen_percent] * 2 +
    [gen_python] * 4 + [gen_javascript] * 4 + [gen_php] * 4 + [gen_sql] * 4 +
    [gen_cpp] * 2 + [gen_fact] * 3 + [gen_instruction] * 3
)

SYS = "You are a helpful, precise assistant."

def to_chat(q, a):
    # Qwen3 chat format
    return (f"<|im_start|>system\n{SYS}<|im_end|>\n"
            f"<|im_start|>user\n{q}<|im_end|>\n"
            f"<|im_start|>assistant\n{a}<|im_end|>\n")

def main(n, out):
    seen = set()
    written = 0
    with open(out, "w") as f:
        tries = 0
        while written < n and tries < n * 20:
            tries += 1
            q, a = random.choice(GENERATORS)()
            key = (q, a)
            if key in seen:
                continue
            seen.add(key)
            f.write(json.dumps({"text": to_chat(q, a)}) + "\n")
            written += 1
    print(f"[make_data] wrote {written} unique examples to {out} ({len(seen)} distinct)")

if __name__ == "__main__":
    import sys
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 2000
    out = sys.argv[2] if len(sys.argv) > 2 else "/home/green-gpu/bonsai-pilot/corpus.jsonl"
    main(n, out)
