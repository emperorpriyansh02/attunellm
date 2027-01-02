#!/usr/bin/env python3
"""tools/draft_bench.py over several engines, each started in turn: with a
model's assistant and without, and another engine with the same.

    python tools/l4_drafts.py --out drafts.json --users 1,8 --engine NAME=COMMAND ...
"""

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import draft_bench  # noqa: E402
from compare import started, stop  # noqa: E402


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--engine", action="append", default=[], metavar="NAME=COMMAND")
    p.add_argument("--out", required=True)
    p.add_argument("--users", default="1,8")
    p.add_argument("--port", type=int, default=8123)
    p.add_argument("--patience", type=float, default=1500)
    args = p.parse_args()
    run = {"name": os.path.basename(args.out).removesuffix(".json"), "engines": {}}
    for spec in args.engine:
        name, _, how = spec.partition("=")
        print(f"== {name}", flush=True)
        server, part = None, f"{args.out}.{name}.part"
        try:
            server, url, model, _ = started(how, args.port, f"{args.out}.{name}.log", args.patience)
            draft_bench.run(argparse.Namespace(url=url, model=model, users=args.users, max_tokens=320, out=part,
                                               same_tasks=False, kinds=",".join(draft_bench.KINDS)))
            with open(part) as f:
                run["engines"][name] = {"tasks": json.load(f)}
        except Exception as e:  # noqa: BLE001 - one engine's failure is a result, not the end
            run["engines"][name] = {"error": f"{type(e).__name__}: {e}"}
            print(run["engines"][name], flush=True)
        finally:
            if server:
                stop(server)
    with open(args.out, "w") as f:
        json.dump(run, f)
    return 0 if all("error" not in r for r in run["engines"].values()) else 1


if __name__ == "__main__":
    sys.exit(main())
