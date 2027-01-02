#!/usr/bin/env python3
"""Whether a release may go out, by what its tests on a GPU measured.

    python tools/l4_gate.py FOLDER NAME...

FOLDER has gputests.log and a NAME.json for each model: of tools/compare.py,
or as senses/NAME of tools/senses.py and drafts/NAME of tools/l4_drafts.py.
A release stops at a GPU test that fails, a model that was not measured, one
that gets more than MATHS of 100 questions fewer right than the best other
engine (or fewer than ALONE where there is none), or is more than SLOWER
slower than the version before. Where another engine is faster it says so, and
that stops nothing. What a model sees, hears and writes is held to the other
engines' within SENSE of what was asked, and its vectors to within CLOSE.
"""

import json
import os
import re
import sys

MATHS, ALONE, SLOWER, LEVEL = 5, 60, 0.05, 0.03
SENSE, CLOSE = 0.1, 0.995
LOADS = [("one", "one chat"), ("short", "short prompts"), ("long", "long prompts")]


def tests(path):
    """(passed, failed) of a cargo test log; None without one."""
    try:
        with open(path) as f:
            found = re.findall(r"^test result: .*?(\d+) passed; (\d+) failed", f.read(), re.M)
    except OSError:
        return None
    return tuple(sum(int(x[i]) for x in found) for i in (0, 1)) if found else None


def judge_senses(name, ours, others):
    out = []
    for sense in ("see", "hear", "transcribe", "write"):
        if sense not in ours:
            continue
        right, n = ours[sense]["right"], ours[sense]["asked"]
        best = max((v[sense]["right"] for v in others.values() if sense in v), default=None)
        least = ALONE * n / 100 if best is None else best - SENSE * n
        beside = "nothing beside it" if best is None else f"the best other {best}"
        out.append(("PASS" if right >= least else "FAIL", f"{name}, {sense}: {right} of {n} right, {beside}"))
    for key, close in ours.items():
        if key.startswith("close to "):
            out.append(("PASS" if close >= CLOSE else "FAIL", f"{name}: vectors {key[9:]}'s but for {1 - close:.5f}"))
    return out or [("FAIL", f"{name}: nothing was checked")]


def judge_drafts(name, ours, others):
    out = []
    for task, mine in ours["tasks"].items():
        for k, v in others.items():
            theirs = v["tasks"].get(task, {}).get("tok_per_s")
            if theirs:
                x = mine["tok_per_s"] / theirs
                level = "BEHIND" if x < 1 - LEVEL else "AHEAD" if x > 1 + LEVEL else "LEVEL"
                out.append((level, f"{name}, {task}: {mine['tok_per_s']} tokens/s, {k} {theirs}"))
    return out


def judge(name, run):
    """Lines of (level, text) about one model."""
    engines = run["engines"]
    ours = engines.get("attunellm", {"error": "not run"})
    if "error" in ours:
        return [("FAIL", f"{name}: {ours['error'][:300]}")]
    if "one" not in ours:
        rest = {k: v for k, v in engines.items() if k != "attunellm"}
        notes = [("NOTE", f"{name}: {k} did not run: {v['error'][:160]}") for k, v in rest.items() if "error" in v]
        well = {k: v for k, v in rest.items() if "error" not in v}
        return notes + (judge_drafts if "tasks" in ours else judge_senses)(name, ours, well)
    out = []
    others = {k: v for k, v in engines.items() if k != "attunellm" and "error" not in v}
    for k, v in engines.items():
        if k != "attunellm" and "error" in v:
            out.append(("NOTE", f"{name}: {k} did not run: {v['error'][:160]}"))
    if "gsm8k" in ours:
        right, n = ours["gsm8k"]["right"], ours["gsm8k"]["questions"]
        best = max((v["gsm8k"]["right"] for v in others.values() if "gsm8k" in v), default=None)
        least = ALONE * n / 100 if best is None else best - MATHS * n / 100
        beside = "nothing beside it" if best is None else f"the best other {best}"
        out.append(("PASS" if right >= least else "FAIL", f"{name}: {right} of {n} sums right, {beside}"))
    for key, load in LOADS:
        mine = ours[key]["tokens_per_s"]
        for k, v in others.items():
            theirs = v[key]["tokens_per_s"]
            if k == "before":
                level = "PASS" if mine >= theirs * (1 - SLOWER) else "FAIL"
                out.append((level, f"{name}, {load}: {mine} tokens/s, {theirs} before"))
            elif mine < theirs * (1 - LEVEL):
                out.append(("BEHIND", f"{name}, {load}: {mine} tokens/s, {k} {theirs}"))
            else:
                out.append(("AHEAD" if mine > theirs * (1 + LEVEL) else "LEVEL", f"{name}, {load}: {mine} tokens/s, {k} {theirs}"))
    return out


def main(folder, names):
    out = []
    counted = tests(os.path.join(folder, "gputests.log"))
    if counted is None:
        out.append(("FAIL", "GPU tests: none ran"))
    else:
        out.append(("FAIL" if counted[1] or not counted[0] else "PASS", f"GPU tests: {counted[0]} passed, {counted[1]} failed"))
    for name in names:
        try:
            with open(os.path.join(folder, name + ".json")) as f:
                out += judge(name, json.load(f))
        except (OSError, ValueError, KeyError) as e:
            out.append(("FAIL", f"{name}: not measured ({type(e).__name__})"))
    for level, text in out:
        print(f"{level:6} {text}")
    failed = sum(level == "FAIL" for level, _ in out)
    print("GATE: PASS" if not failed else f"GATE: FAIL, {failed} to look at")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1], sys.argv[2:]))
