#!/usr/bin/env python3
"""tools/draft_bench.py over several engines, each started in turn: with a
model that drafts and without, and other engines with the same. What an engine
did is kept as soon as it is done: run again, it starts only the others.

    python tools/l4_drafts.py --out drafts.json --users 1,8 --engine NAME=COMMAND ...
    python tools/l4_drafts.py --table drafts.json
"""

import argparse
import json
import os
import re
import sys
import time
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import draft_bench  # noqa: E402
from compare import started, stop  # noqa: E402


def table(run):
    """Tokens a second by task, an engine a column, the fastest in bold."""
    ran = {k: v["tasks"] for k, v in run["engines"].items() if "tasks" in v}
    lines = ["| Users | Task | " + " | ".join(ran) + " |", "| --- | --- |" + " --- |" * len(ran)]
    for key in next(iter(ran.values()), {}):
        kind, users = key.split("/")
        row = [t.get(key, {}).get("tok_per_s") for t in ran.values()]
        best = max(x for x in row if x)
        lines.append(f"| {users} | {kind} | " + " | ".join("" if x is None else f"**{x}**" if x == best else str(x) for x in row) + " |")
    lines += [f"{k}: {v['error'][:300]}" for k, v in run["engines"].items() if "error" in v]
    return "\n".join(lines)


class Guesses:
    """What became of an engine's guesses in each task, by what it says of all
    it has made since it started: ours in its log, those from the text and
    those of a model apart; vLLM at /metrics. Nothing of one that says nothing."""

    def __init__(self, url, log):
        self.url, self.log, self.before = url, log, {}

    def all(self):
        with open(self.log, errors="replace") as f:
            ours = re.findall(r"^drafts: (\d+) of (\d+) tokens right in \d+ drafts, a head's (\d+) of (\d+)", f.read(), re.M)
        if ours:
            right, made, by_model, its = map(int, ours[-1])
            return {"text": (right - by_model, made - its), "model": (by_model, its)}
        try:
            with urllib.request.urlopen(self.url + "/metrics", timeout=10) as r:
                text = r.read().decode(errors="replace")
        except OSError:
            return {}
        n = [sum(float(v) for v in re.findall(rf"^vllm:spec_decode_num_{k}_tokens(?:_total)?(?:{{.*}})? (\S+)$", text, re.M))
             for k in ("accepted", "draft")]
        return {"all": tuple(map(int, n))} if n[1] else {}

    def __call__(self):
        time.sleep(1)  # the log's line comes when the engine has nothing to do
        now, before = self.all(), self.before
        self.before = now
        new = {k: [a - b for a, b in zip(v, before.get(k, (0, 0)))] for k, v in now.items()}
        return {"guesses": {k: {"right": v[0], "made": v[1]} for k, v in new.items()}} if new else {}


def guesses(run):
    """Right guesses of all made by task, a column for each engine's source."""
    ran = {k: v["tasks"] for k, v in run["engines"].items() if "tasks" in v}
    columns = [(k, s) for k, t in ran.items() for s in ("text", "model", "all")
               if any(r.get("guesses", {}).get(s, {}).get("made") for r in t.values())]
    lines = ["| Users | Task | " + " | ".join(f"{k}, {s}" for k, s in columns) + " |", "| --- | --- |" + " --- |" * len(columns)]
    for key in next(iter(ran.values()), {}):
        kind, users = key.split("/")
        row = [ran[k].get(key, {}).get("guesses", {}).get(s, {}) for k, s in columns]
        row = [f"{g['right']} of {g['made']} ({g['right'] / g['made']:.0%})" if g.get("made") else "" for g in row]
        lines.append(f"| {users} | {kind} | " + " | ".join(row) + " |")
    return "\n".join(lines)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--engine", action="append", default=[], metavar="NAME=COMMAND")
    p.add_argument("--out")
    p.add_argument("--table", metavar="FILE")
    p.add_argument("--users", default="1,8")
    p.add_argument("--port", type=int, default=8123)
    p.add_argument("--patience", type=float, default=1500)
    args = p.parse_args()
    if args.table:
        with open(args.table) as f:
            run = json.load(f)
        print(f"{table(run)}\n\nRight guesses, of all made:\n{guesses(run)}")
        return 0
    run = {"name": os.path.basename(args.out).removesuffix(".json"), "engines": {}}
    if os.path.exists(args.out):
        with open(args.out) as f:
            run["engines"] = {k: v for k, v in json.load(f)["engines"].items() if "tasks" in v}
    for spec in args.engine:
        name, _, how = spec.partition("=")
        if name in run["engines"]:
            print(f"== {name}: have it", flush=True)
            continue
        print(f"== {name}", flush=True)
        server, part = None, f"{args.out}.{name}.part"
        try:
            server, url, model, _ = started(how, args.port, f"{args.out}.{name}.log", args.patience)
            draft_bench.run(argparse.Namespace(url=url, model=model, users=args.users, max_tokens=320, out=part,
                                               same_tasks=False, kinds=",".join(draft_bench.KINDS)),
                            Guesses(url, f"{args.out}.{name}.log"))
            with open(part) as f:
                run["engines"][name] = {"tasks": json.load(f), "command": how}
        except Exception as e:  # noqa: BLE001 - one engine's failure is a result, not the end
            run["engines"][name] = {"error": f"{type(e).__name__}: {e}", "command": how}
            print(run["engines"][name], flush=True)
        finally:
            if server:
                stop(server)
        with open(args.out + ".new", "w") as f:
            json.dump(run, f)
        os.replace(args.out + ".new", args.out)
    return 0 if all("error" not in r for r in run["engines"].values()) else 1


if __name__ == "__main__":
    sys.exit(main())
