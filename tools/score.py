"""Scores a running server on GSM8K and MMLU, over its OpenAI API: the same
questions to AttuneLLM, vLLM or SGLang, so a precision, a kernel or a KV
cache format is judged by the answers it gives.

    python tools/score.py http://localhost:8000 OUT.json --gsm8k DIR [--mmlu DIR]
        [--questions 200] [--together 64] [--compare OTHER.json]

DIR for GSM8K holds train.jsonl and test.jsonl (github.com/openai/
grade-school-math); for MMLU, dev and test as parquet files (cais/mmlu's
`all` folder; needs pandas). Both are asked five-shot and greedily through
/v1/completions, as the papers do: GSM8K is right when the last number of
the answer is, MMLU when the next token is the letter.

--compare counts the questions this server and an earlier run's answered
differently: two engines with one model should differ on few.
"""

import argparse
import concurrent.futures
import glob
import json
import os
import random
import re
import time
import urllib.error
import urllib.request

LETTERS = "ABCD"


def ask(url, model, prompt, max_tokens, stop):
    body = {"model": model, "prompt": prompt, "max_tokens": max_tokens, "temperature": 0.0, "stop": stop}
    req = urllib.request.Request(url + "/v1/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=900) as r:
            reply = json.load(r)
    except urllib.error.HTTPError as e:  # one failure is an answer missed, not the end
        print("FAILED", e.code, e.read()[:500], flush=True)
        return "", 0
    return reply["choices"][0]["text"], reply.get("usage", {}).get("completion_tokens", 0)


def last_number(text):
    found = re.findall(r"-?\d[\d,]*(?:\.\d+)?", text)
    return float(found[-1].replace(",", "")) if found else None


def gsm8k(folder, n):
    """(prompt, right answer) pairs, the first five training problems before each."""
    def read(name):
        with open(os.path.join(folder, name), encoding="utf-8") as f:
            return [json.loads(line) for line in f if line.strip()]
    shots = "".join(f"Question: {q['question']}\nAnswer: {q['answer']}\n\n" for q in read("train.jsonl")[:5])
    test = read("test.jsonl")
    random.Random(0).shuffle(test)
    return [(shots + f"Question: {q['question']}\nAnswer:", last_number(q["answer"])) for q in test[:n]]


def mmlu(folder, n):
    """(prompt, right letter) pairs over all subjects, five of the subject's before each."""
    import pandas as pd

    def read(split):
        files = sorted(glob.glob(os.path.join(folder, "**", f"{split}*.parquet"), recursive=True))
        return pd.concat([pd.read_parquet(f) for f in files]).to_dict("records")

    def show(q, answer):
        choices = "\n".join(f"{c}. {t}" for c, t in zip(LETTERS, q["choices"]))
        return f"{q['question'].strip()}\n{choices}\nAnswer:" + (f" {LETTERS[q['answer']]}\n\n" if answer else "")

    shots = {}
    for q in read("dev"):
        shots.setdefault(q["subject"], []).append(show(q, True))
    test = read("test")
    random.Random(0).shuffle(test)
    out = []
    for q in test[:n]:
        subject = q["subject"].replace("_", " ")
        head = f"The following are multiple choice questions (with answers) about {subject}.\n\n"
        out.append((head + "".join(shots[q["subject"]][:5]) + show(q, False), LETTERS[q["answer"]]))
    return out


def score(url, model, questions, together, max_tokens, stop, read):
    start = time.time()
    with concurrent.futures.ThreadPoolExecutor(together) as pool:
        replies = list(pool.map(lambda q: ask(url, model, q[0], max_tokens, stop), questions))
    seconds = time.time() - start
    answers = [read(text) for text, _ in replies]
    right = sum(a == want for a, (_, want) in zip(answers, questions))
    return {"questions": len(questions), "right": right, "score": round(right / len(questions), 4),
            "seconds": round(seconds, 1), "tokens_per_second": round(sum(t for _, t in replies) / seconds, 1),
            "answers": answers}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("url")
    ap.add_argument("out")
    ap.add_argument("--gsm8k")
    ap.add_argument("--mmlu")
    ap.add_argument("--questions", type=int, default=200)
    ap.add_argument("--together", type=int, default=64)
    ap.add_argument("--compare")
    a = ap.parse_args()
    url = a.url.rstrip("/")
    with urllib.request.urlopen(url + "/v1/models", timeout=60) as r:
        model = json.load(r)["data"][0]["id"]
    out = {"model": model}
    if a.gsm8k:
        out["gsm8k"] = score(url, model, gsm8k(a.gsm8k, a.questions), a.together, 256,
                             ["Question:", "\n\n\n"], last_number)
    if a.mmlu:
        letter = lambda text: (text.strip() or "?")[0]
        out["mmlu"] = score(url, model, mmlu(a.mmlu, a.questions), a.together, 1, None, letter)
    with open(a.out, "w") as f:
        json.dump(out, f)
    other = {}
    if a.compare:
        with open(a.compare) as f:
            other = json.load(f)
    for name in ("gsm8k", "mmlu"):
        if name in out:
            r = {k: v for k, v in out[name].items() if k != "answers"}
            if name in other:
                r["answered_differently"] = sum(x != y for x, y in zip(out[name]["answers"], other[name]["answers"]))
                r["other_score"] = other[name]["score"]
            print("SCORE", json.dumps({"set": name, **r}), flush=True)


if __name__ == "__main__":
    main()
