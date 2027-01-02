"""Speed of a server at tasks whose answers repeat their prompts to different
degrees, for speculative decoding. Works with any OpenAI-compatible server.

    python tools/draft_bench.py --url http://127.0.0.1:8000 --model m \
        --users 1,8,64 --out drafts.json
    python tools/draft_bench.py --compare plain.json drafts.json

Every kind has four tasks, answered greedily. With N users, N requests are
open at a time until each kind's have been answered (at least one round of its
four tasks). Every request is about other names, numbers and things; with
`--same-tasks` only the four tasks' numbers differ, as before 29 December 2026,
which rewards drafts from other requests' answers. `--compare` says how many
answers of two files are equal: drafts must not change what a model says, but
a GPU's rounding depends on the batch, so a few long answers may differ
between any two runs.
"""

import argparse
import concurrent.futures
import json
import random
import time
import urllib.request

DOCUMENT = """The Severn bridge toll office opened in 1966. For its first ten \
years it was run by eleven clerks, who wrote every crossing by hand into \
ledgers. In 1977 the office bought its first counting machine, which failed so \
often in wet weather that the clerks kept their ledgers for another four \
years. The toll was two shillings and sixpence for a car and nothing for a \
bicycle. After the second bridge opened in 1996, traffic on the first fell by \
about two thirds, and six of the booths were closed. Tolls on both bridges \
ended on 17 December 2018. The ledgers are kept in the county archive in \
Gloucester, where they may be read on Tuesdays and Thursdays by appointment. A \
volunteer group has copied the years 1966 to 1971 into a table, and hopes to \
finish the rest by 2030."""

ORDERS = """Order 1041: Maria Keller, 3 desk lamps at 24.50 EUR, ship to Hamburg.
Order 1042: Tom Osei, 1 office chair at 189.00 EUR, ship to Accra.
Order 1043: Lin Wei, 12 notebooks at 3.20 EUR, ship to Singapore.
Order 1044: Ana Duarte, 2 monitors at 210.00 EUR, ship to Porto.
Order 1045: Jonas Berg, 5 keyboards at 45.90 EUR, ship to Oslo."""

SEARCH = '''def find_right(a, x, lo=0, hi=None, *, key=None):
    """Return the index where to insert x in list a, sorted already.

    All before the index are at most x, and all from it on are above x. Slice
    bounds lo and hi limit the part of a that is searched.
    """
    if lo < 0:
        raise ValueError('lo must be non-negative')
    if hi is None:
        hi = len(a)
    if key is None:
        while lo < hi:
            mid = (lo + hi) // 2
            if x < a[mid]:
                hi = mid
            else:
                lo = mid + 1
    else:
        while lo < hi:
            mid = (lo + hi) // 2
            if x < key(a[mid]):
                hi = mid
            else:
                lo = mid + 1
    return lo
'''

QUEUE = '''class JobQueue:
    # "Jobs" wait here until a "worker" takes them.
    def __init__(self, limit):
        self.limit = limit
        self.jobs = []
        self.done = 0

    def put(self, job):
        # A "full" queue refuses the job.
        if len(self.jobs) >= self.limit:
            return False
        self.jobs.append(job)
        return True

    def take(self):
        # The "oldest" job comes first.
        if not self.jobs:
            return None
        self.done += 1
        return self.jobs.pop(0)

    def waiting(self):
        return len(self.jobs)
'''


THINGS = (
    "bicycle camera guitar sofa laptop kayak tent piano drill violin printer telescope boat watch oven tractor lawnmower "
    "scooter microscope sewing machine|fridge desk lamp|mirror carpet bookshelf caravan surfboard treadmill projector typewriter"
).replace("sewing machine|", "sewing-machine ").replace("desk lamp|", "desk-lamp ").split()
PLACES = "Severn Tamar Humber Mersey Tyne Clyde Forth Tay Medway Orwell Avon Wye Usk Dee Tees Wear".split()
TOWNS = "Hamburg Accra Singapore Porto Oslo Lima Quebec Osaka Leeds Tunis Riga Perth Bergen Cork Turin Ghent".split()
PEOPLE = (
    "Maria Keller|Tom Osei|Lin Wei|Ana Duarte|Jonas Berg|Ruth Adler|Sam Okoro|Nina Petrov|Omar Haddad|Ivy Chen|"
    "Paul Marsh|Leila Aziz|Hugo Lindt|Mei Tanaka|Carl Novak|Rosa Vidal"
).split("|")
GOODS = "lamps chairs notebooks monitors keyboards shelves folders headsets tables printers cables clocks".split()


def code(text):
    return f"\n\n```python\n{text}```"


def tasks(kind, i, same):
    """Task `i` of a kind: one of four, about other names, numbers and things
    each time, or always the same ones."""
    r = random.Random(0 if same else i)
    document, orders, search, queue = DOCUMENT, ORDERS, SEARCH, QUEUE
    pick = lambda words: r.choice(words)
    if not same:
        year = r.randint(1890, 1970)
        for old, new in (
            ("Severn", pick(PLACES)), ("Gloucester", pick(TOWNS)), ("eleven", str(r.randint(5, 40))),
            ("1966", str(year)), ("1977", str(year + r.randint(6, 15))), ("1996", str(year + r.randint(20, 40))),
            ("1971", str(year + 5)), ("2018", str(year + r.randint(41, 55))), ("two shillings", f"{r.randint(3, 9)} shillings"),
        ):
            document = document.replace(old, new)
        orders = "\n".join(
            f"Order {r.randint(1000, 9999)}: {pick(PEOPLE)}, {r.randint(1, 20)} {pick(GOODS)} at {r.randint(200, 30000) / 100:.2f} EUR, "
            f"ship to {pick(TOWNS)}." for _ in range(5)
        )
        for old, new in (("find_right", f"{pick(['find', 'locate', 'seek', 'place'])}_{pick(THINGS).replace('-', '_')}"), ("mid", pick(["mid", "half", "centre", "probe", "m"]))):
            search = search.replace(old, new)
        for old, new in (("JobQueue", pick(THINGS).title().replace("-", "") + pick(["Queue", "Line", "Store", "Buffer"])), ("job", pick(["job", "item", "task", "parcel", "order"])), ("done", pick(["done", "served", "sent", "handled"]))):
            queue = queue.replace(old, new)
    a, b, c = r.randint(20, 90), r.randint(2, 9), r.randint(11, 95)
    thing, other = (pick(THINGS), pick(THINGS)) if not same else ("bicycle", "refrigerator")
    return {
        "edit": [
            "Rename the parameter `a` to `items` everywhere in this code and return the whole code, nothing else." + code(search),
            "Add type hints to every method of this class and return the whole class, nothing else." + code(queue),
            "Change the double quotes in the comments to single quotes and return the whole class, nothing else." + code(queue),
            "Correct the spelling of this text and return it in full, nothing else: "
            + document.replace("which", "wich").replace("years", "yaers"),
        ],
        "quote": [
            document + "\n\n" + ask
            for ask in (
                "Quote the sentences about the counting machine, then explain them in one sentence.",
                "List every date in the text with the sentence it stands in.",
                "Summarize the text in five bullet points.",
                "Which facts does the text give about the ledgers? Answer with quotes.",
            )
        ],
        "extract": [
            orders + "\n\n" + ask
            for ask in (
                "Give these orders as a JSON list with the keys order, customer, item, count, price_eur, city.",
                "Give these orders as a Markdown table with the columns Order, Customer, Item, Count, Price, City.",
                "Write one SQL INSERT statement per order for a table orders(id, customer, item, count, price, city).",
                "Write a short confirmation email for each of the first three orders.",
            )
        ],
        "chat": [
            f"What should I look at when I buy a used {thing}?",
            f"Explain to a ten-year-old how a {other} is made, and how a {thing} is." if not same else f"Explain to a ten-year-old how a {other} is made.",
            f"Write a short story about someone in {pick(TOWNS)} who finds a {thing}.",
            f"What are the main differences between a {thing} and a {other}?",
        ],
        "math": [
            f"A club sold {2 * a} tickets in April and half as many in May. How many did it sell altogether? Think step by step.",
            f"A train leaves at {b}:{a % 50 + 10} and travels {3 * c} km at {c} km/h. When does it arrive? Think step by step.",
            f"A shop lowers a price of {10 * a} euros by {b}%, then by a further 10%. What is the final price? Think step by step.",
            f"Babysitting pays {b + 6} dollars an hour. What do {c} minutes pay? Think step by step.",
        ],
    }[kind][i % 4]


KINDS = ["edit", "quote", "extract", "chat", "math"]


def ask(args, prompt):
    body = {
        "model": args.model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": args.max_tokens,
        "temperature": 0,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    request = urllib.request.Request(
        args.url.rstrip("/") + "/v1/chat/completions",
        json.dumps(body).encode(),
        {"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=600) as r:
        answer = json.load(r)
    return answer["choices"][0]["message"]["content"], answer["usage"]["completion_tokens"]


def run(args, after=None):
    """`after()` gives what else to keep of each task, once it is answered."""
    ask(args, "Say hello.")
    if after:
        after()
    results = {}
    asked = 0  # no task comes twice, nor again with more users
    for users in (int(u) for u in args.users.split(",")):
        n = max(4, users)
        for kind in args.kinds.split(","):
            prompts = [f"Task {i + 1}. {tasks(kind, asked + i, args.same_tasks)}" for i in range(n)]
            with concurrent.futures.ThreadPoolExecutor(users) as pool:
                start = time.perf_counter()
                answers = list(pool.map(lambda p: ask(args, p), prompts))
                seconds = time.perf_counter() - start
            tokens = sum(t for _, t in answers)
            results[f"{kind}/{users}"] = {
                "tok_per_s": round(tokens / seconds, 1),
                "tokens": tokens,
                "seconds": round(seconds, 2),
                "answers": [a for a, _ in answers],
                **(after() if after else {}),
            }
            print(f"{kind:>8} {users:>3} users: {tokens / seconds:8.1f} tok/s, {tokens} tokens", flush=True)
        asked += n
    if args.out:
        with open(args.out, "w") as f:
            json.dump(results, f)


def compare(first, second):
    with open(first) as f, open(second) as g:
        a, b = json.load(f), json.load(g)
    for name in (n for n in a if n in b):
        x, y = a[name], b[name]
        same = sum(p == q for p, q in zip(x["answers"], y["answers"]))
        ratio = y["tok_per_s"] / x["tok_per_s"]
        print(f"{name:>10}: {same} of {len(x['answers'])} answers equal, speed x{ratio:.2f}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--url", default="http://127.0.0.1:8000")
    p.add_argument("--model", default="m")
    p.add_argument("--users", default="1,8,64")
    p.add_argument("--max-tokens", type=int, default=320)
    p.add_argument("--out")
    p.add_argument("--same-tasks", action="store_true")
    p.add_argument("--kinds", default=",".join(KINDS))
    p.add_argument("--compare", nargs=2, metavar="FILE")
    args = p.parse_args()
    if args.compare:
        compare(*args.compare)
    else:
        run(args)
