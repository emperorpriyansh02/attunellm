"""AttuneLLM beside vLLM, SGLang and Ollama on one GPU: each server is started
in turn, given the same requests, timed, and stopped.

    python tools/compare.py --chats 16 --out nvfp4.json \
        --engine "attunellm=attunellm serve nvidia/Qwen3.6-27B-NVFP4 --port {port}" \
        --engine "vllm=vllm serve nvidia/Qwen3.6-27B-NVFP4 --port {port} --max-model-len 4096"
    python tools/compare.py --chats 16 --out q4.json \
        --engine "attunellm=attunellm serve ./model.gguf --port {port}" \
        --running "ollama=http://127.0.0.1:11434 qwen27"
    python tools/compare.py --table nvfp4.json q4.json

--running measures a server that is up already and names its model, as with
Ollama; the script does not stop it. Three loads: one chat of a short prompt;
--chats of them at once; and as many with prompts of about 1,300 tokens. Every
request is about other names and numbers, so no prefix cache helps, and asks
for the same number of tokens whatever the model would say (Ollama may stop
earlier: its own tokens are counted). The answers to four plain questions are
kept, to read side by side: a fast wrong answer is no answer. --gsm8k DIR adds
a score on that many school maths --questions (tools/score.py says what DIR
holds).
"""

import argparse
import concurrent.futures
import json
import os
import random
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import score  # noqa: E402

QUESTIONS = [
    "The capital of Australia is",
    "Question: A baker makes 12 trays of 8 rolls and sells 71. How many are left?\nAnswer:",
    "def is_prime(n):\n    \"\"\"Whether n is prime.\"\"\"\n",
    "Translate to French: The library opens at nine on Mondays.\nFrench:",
]
WORDS = ("harbour copper lantern violin glacier orchard compass thunder marble saffron engine willow "
         "canyon mirror velvet beacon quarry falcon ember meadow anchor cobalt drift pepper").split()


def prompt(i, words):
    """A text of about 1.4 tokens a word, no two alike."""
    r = random.Random(1000 * words + i)
    text = f"Report {r.randrange(10**6)} on the {r.choice(WORDS)} survey.\n"
    while len(text.split()) < words:
        text += (f"Site {r.randrange(1000)}: the {r.choice(WORDS)} {r.choice(WORDS)} was measured "
                 f"at {r.randrange(1000)} metres by team {r.randrange(100)}. ")
    return text + "\nIn short, the survey found that"


def ask(url, model, text, tokens):
    """(seconds to the first token, seconds in all, tokens, the text)."""
    body = {"model": model, "prompt": text, "max_tokens": tokens, "temperature": 0.0, "ignore_eos": True,
            "stream": True, "stream_options": {"include_usage": True}}
    request = urllib.request.Request(url + "/v1/completions", json.dumps(body).encode(),
                                     {"Content-Type": "application/json"})
    start, first, count, usage, out = time.time(), None, 0, None, []
    with urllib.request.urlopen(request, timeout=1800) as reply:
        for line in reply:
            line = line.decode().strip()
            if not line.startswith("data:") or line == "data: [DONE]":
                continue
            event = json.loads(line[5:])
            usage = event.get("usage") or usage
            for choice in event.get("choices") or []:
                if choice.get("text"):
                    first = first or time.time()
                    count += 1
                    out.append(choice["text"])
    end = time.time()
    return (first or end) - start, end - start, (usage or {}).get("completion_tokens", count), "".join(out)


def load(url, model, prompts, tokens):
    """All the prompts at once."""
    start = time.time()
    with concurrent.futures.ThreadPoolExecutor(len(prompts)) as pool:
        got = list(pool.map(lambda p: ask(url, model, p, tokens), prompts))
    seconds = time.time() - start
    firsts = sorted(g[0] for g in got)
    # What a chat sees once it answers.
    each = sorted((g[2] - 1) / max(g[1] - g[0], 1e-9) for g in got)
    return {"tokens_per_s": round(sum(g[2] for g in got) / seconds, 1), "tokens": sum(g[2] for g in got),
            "seconds": round(seconds, 2), "first_token_s": round(firsts[len(firsts) // 2], 2),
            "per_chat": round(each[len(each) // 2], 1)}


def gpu_memory():
    """MB in use on the first GPU, by everything."""
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=30).stdout
        return int(out.split()[0])
    except (OSError, ValueError, IndexError, subprocess.TimeoutExpired):
        return None


def model_of(url):
    with urllib.request.urlopen(url + "/v1/models", timeout=10) as r:
        return json.load(r)["data"][0]["id"]


def measure(url, model, args):
    ask(url, model, prompt(0, 40), 16)  # whatever a first request sets up
    out = {"one": load(url, model, [prompt(1, 40)], args.tokens)}
    for name, words in (("short", 40), ("long", 900)):
        prompts = [prompt(100 + i, words) for i in range(args.chats)]
        load(url, model, [prompt(500 + i, words) for i in range(args.chats)], 8)
        out[name] = load(url, model, prompts, args.tokens)
    out["gpu_mb"] = gpu_memory()
    if args.gsm8k:
        questions = score.gsm8k(args.gsm8k, args.questions)
        got = score.score(url, model, questions, args.chats, 256, ["Question:", "\n\n\n"], score.last_number)
        out["gsm8k"] = {k: got[k] for k in ("questions", "right", "tokens_per_second")}
    out["answers"] = [ask(url, model, q, 40)[3] for q in QUESTIONS]
    return out


def started(command, port, log, patience):
    """The server of `command`, once it answers."""
    with open(log, "w") as f:
        server = subprocess.Popen(command.replace("{port}", str(port)), shell=True, stdout=f, stderr=f,
                                  start_new_session=True)
    url, begin = f"http://127.0.0.1:{port}", time.time()
    while time.time() - begin < patience:
        if server.poll() is not None:
            break
        try:
            return server, url, model_of(url), round(time.time() - begin, 1)
        except (OSError, ValueError, KeyError, IndexError, urllib.error.URLError):
            time.sleep(1)
    stop(server)
    with open(log) as f:
        raise RuntimeError("did not start: " + " | ".join(f.read().strip().splitlines()[-4:])[-900:])


def stop(server):
    for how in (signal.SIGTERM, signal.SIGKILL):
        try:
            os.killpg(server.pid, how)
            server.wait(60)
        except (ProcessLookupError, subprocess.TimeoutExpired):
            continue
    time.sleep(5)  # the driver takes a moment to have the memory back


def table(files):
    lines = ["| Model | Engine | One chat, tok/s | Short prompts, tok/s | Long prompts, tok/s | First token of a long one, s | GPU memory, GB | Start, s | Maths right |",
             "| --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for name in files:
        with open(name) as f:
            run = json.load(f)
        for engine, r in run["engines"].items():
            if "error" in r:
                lines.append(f"| {run['name']} | {engine} | {r['error'][:160].replace('|', '/')} | | | | | | |")
                continue
            memory = f"{r['gpu_mb'] / 1000:.1f}" if r.get("gpu_mb") else ""
            maths = f"{r['gsm8k']['right']} of {r['gsm8k']['questions']}" if "gsm8k" in r else ""
            lines.append(f"| {run['name']} | {engine} | {r['one']['tokens_per_s']} | {r['short']['tokens_per_s']} | "
                         f"{r['long']['tokens_per_s']} | {r['long']['first_token_s']} | {memory} | {r.get('start_s', '')} | {maths} |")
    return "\n".join(lines)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--engine", action="append", default=[], metavar="NAME=COMMAND")
    p.add_argument("--running", action="append", default=[], metavar="NAME=URL MODEL")
    p.add_argument("--name", help="the model's, in the table (default: --out without .json)")
    p.add_argument("--chats", type=int, default=16)
    p.add_argument("--tokens", type=int, default=128)
    p.add_argument("--port", type=int, default=8123)
    p.add_argument("--patience", type=float, default=1500, help="seconds a server may take to start")
    p.add_argument("--gsm8k", metavar="DIR")
    p.add_argument("--questions", type=int, default=100)
    p.add_argument("--out", default="compare.json")
    p.add_argument("--table", nargs="+", metavar="FILE")
    args = p.parse_args()
    if args.table:
        return print(table(args.table))
    run = {"name": args.name or os.path.basename(args.out).removesuffix(".json"), "chats": args.chats,
           "tokens": args.tokens, "engines": {}}
    for spec in args.engine + args.running:
        name, _, how = spec.partition("=")
        print(f"== {name}", flush=True)
        server = None
        try:
            if spec in args.engine:
                server, url, model, seconds = started(how, args.port, f"{args.out}.{name}.log", args.patience)
                result = {"start_s": seconds, **measure(url, model, args)}
            else:
                url, model = how.split()
                result = measure(url, model, args)
        except Exception as e:  # noqa: BLE001 - one engine's failure is a result, not the end
            result = {"error": f"{type(e).__name__}: {e}"}
        finally:
            if server:
                stop(server)
        run["engines"][name] = result
        print(json.dumps({k: v for k, v in result.items() if k != "answers"}), flush=True)
        for answer in result.get("answers", []):
            print("   ", repr(answer[:110]), flush=True)
        with open(args.out, "w") as f:  # what is measured is kept, whatever comes next
            json.dump(run, f, indent=1)
    print(table([args.out]))
    return 0 if all("error" not in r for r in run["engines"].values()) else 1


if __name__ == "__main__":
    sys.exit(main())
