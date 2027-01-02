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
import sys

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
            print(table(json.load(f)))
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
                                               same_tasks=False, kinds=",".join(draft_bench.KINDS)))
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
