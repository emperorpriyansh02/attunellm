"""Tries changed versions of a kernel on this machine's GPU and says which are
faster and still right:

    python tools/kernel_lab/lab.py matmul --out ~/lab [--captured DIR] [--minutes 60]

The kernels are `matmul` (a prompt's products by 4-bit weights) and
`attention` (a prompt's rows after a long text); the versions are in
variants.py, each some edits of the files in crates/attunellm-cuda/kernels.
A version is built beside the present kernels and has to give their answers
without writing outside its buffers (measure.py) before it is timed. Those
that are clearly faster are timed once more, and then tried together. The
kernels themselves are not changed.

It may be stopped at any moment: run again with the same --out, it goes on
after the last version it finished. Needs nvcc, a GPU and numpy."""
import argparse
import hashlib
import json
import os
import shutil
import signal
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import variants

HERE = Path(__file__).resolve().parent
KERNELS = HERE.parents[1] / "crates/attunellm-cuda/kernels"
# A version is faster by this much at least, by its times' spread, and by half
# as much again as the present kernel differs from itself.
LEAST, SELF = 0.01, 1.5
HANGS_S = 900

GEMMA, CLAUDE = {"code": 9, "group": 32, "x_half": 1, "out_half": 0}, {"code": 15, "group": 32, "x_half": 1, "out_half": 0}
CASES = {
    # Calls a step of Gemma 4 12B (Q4_0, 2,048 tokens) and of a 27B (Q4_K, 1,024 tokens).
    "matmul": [dict(GEMMA, name=f"gemma {o}x{c}", outs=o, cols=c, rows=2048, weight=n) for o, c, n in
               [(30720, 3840, 48), (3840, 15360, 48), (8192, 3840, 40), (3840, 4096, 40)]]
    + [dict(CLAUDE, name=f"27b {o}x{c}", outs=o, cols=c, rows=1024, weight=n) for o, c, n in
       [(34816, 5120, 64), (5120, 17408, 64), (10240, 5120, 48), (5120, 6144, 64)]],
    "attention": [
        dict(name="gemma full, 65536", heads=16, kv_heads=1, dim=512, rows=2048, window=0, tokens=65536, weight=8),
        dict(name="gemma full, 8192", heads=16, kv_heads=1, dim=512, rows=2048, window=0, tokens=8192, weight=1),
        dict(name="gemma window", heads=16, kv_heads=8, dim=256, rows=2048, window=1024, tokens=8192, weight=40),
        dict(name="27b, 65536", heads=24, kv_heads=4, dim=256, rows=1024, window=0, tokens=65536, weight=16),
    ],
}


def cases_of(kernel, captured):
    cases = [dict(c, kernel_of=kernel) for c in CASES[kernel]]
    for file in sorted(Path(captured).glob(f"{kernel}-*.json")) if captured else []:
        call = json.loads(file.read_text())
        call = {k: str(file.parent / v) if isinstance(v, str) else v if k in ("softcap", "scale") else int(v)
                for k, v in call.items()}
        # Prompt steps only: tensor-prefill, and products of many rows.
        if call["rows"] >= 256 and call.get("kernel", 7) == 7 and call.get("code", 9) != 8:
            cases.append(dict(call, name=f"captured {file.stem}", kernel_of=kernel, weight=0))
    return cases


class Lab:
    def __init__(self, args):
        self.kernel, self.out = args.kernel, Path(args.out).expanduser().resolve() / args.kernel
        self.kernels, self.until = Path(args.kernels).resolve(), time.time() + 60 * args.minutes
        self.nvcc = os.environ.get("NVCC", "nvcc")
        arch = os.environ.get("ATTUNELLM_CUDA_ARCH", "sm_89").removeprefix("sm_")
        self.flags = ["-O3", "-std=c++17", "-Xcompiler", "-fPIC", "-gencode", f"arch=compute_{arch},code=sm_{arch}"]
        self.cuda = os.environ.get("CUDA_PATH", "/usr/local/cuda")
        self.out.mkdir(parents=True, exist_ok=True)
        self.files = {f.name: f.read_text() for f in self.kernels.iterdir() if f.is_file()}
        self.cases = cases_of(args.kernel, args.captured)
        self.log = self.out / "results.jsonl"
        state = json.dumps([self.files, self.cases, self.flags, (HERE / "measure.py").read_text()], sort_keys=True)
        self.state = hashlib.sha256(state.encode()).hexdigest()[:12]
        self.known, self.least = {}, LEAST
        self.trusted = False  # once the present kernels were measured beside themselves
        for line in self.log.read_text().splitlines() if self.log.exists() else []:
            try:
                entry = json.loads(line)
            except ValueError:
                continue  # it was stopped as it wrote this one
            if entry["state"] == self.state:
                self.known[entry["key"]] = entry
        (self.out / "cases.json").write_text(json.dumps(self.cases))

    def objects(self, files, names, folder):
        """`names` of `files` compiled in `folder`: their objects, or what nvcc said."""
        shutil.rmtree(folder, ignore_errors=True)
        folder.mkdir(parents=True)
        for name, text in files.items():
            (folder / name).write_text(text)

        def build(name):
            to = folder / name.replace(".cu", ".o")
            ran = subprocess.run([self.nvcc, *self.flags, "-I", folder, "-c", folder / name, "-o", to],
                                 capture_output=True, text=True)
            return to if ran.returncode == 0 else ran.stderr[-1500:]

        with ThreadPoolExecutor(4) as pool:
            return dict(zip(names, pool.map(build, names)))

    def link(self, objects, to):
        ran = subprocess.run([self.nvcc, *self.flags, "-shared", "-Xlinker", "-Bsymbolic", *objects, "-o", to,
                              f"-L{self.cuda}/lib64", "-lcublas"], capture_output=True, text=True)
        if ran.returncode != 0:
            raise SystemExit(f"{to}: {ran.stderr[-1500:]}")

    def base(self):
        """The present kernels, built once."""
        folder = self.out / f"base-{self.state}"
        self.base_so, done = folder / "base.so", folder / "done"
        units = [n for n in self.files if n.endswith(".cu")]
        if not done.exists():
            built = self.objects(self.files, units, folder)
            for name, o in built.items():
                if isinstance(o, str):
                    raise SystemExit(f"{name}: {o}")
            self.link(built.values(), self.base_so)
            done.touch()
        self.base_objects = {n: folder / n.replace(".cu", ".o") for n in units}

    def changed(self, edits):
        """The files with `edits`, or None if one of them does not fit."""
        files = dict(self.files)
        for name, old, new in edits:
            if files[name].count(old) != 1:
                return None
            files[name] = files[name].replace(old, new)
        return {n: t for n, t in files.items() if t != self.files[n]}, files

    def run(self, name, edits, again=0):
        """The entry of a version, measured if it was not before."""
        key = hashlib.sha256(json.dumps([name, edits, again]).encode()).hexdigest()[:12]
        if key in self.known:
            return self.known[key]
        if time.time() > self.until:
            raise TimeoutError
        entry = {"state": self.state, "key": key, "name": name, "again": again}
        made = self.changed(edits)
        if made is None:
            return self.note(entry | {"verdict": "does not fit"})
        touched, files = made
        folder = self.out / "work"
        # A header is in every unit that includes it.
        units = [n for n in self.base_objects if n in touched or any(h in files[n] for h in touched if h != n)]
        built = self.objects(files, units, folder)
        for unit, o in built.items():
            if isinstance(o, str):
                return self.note(entry | {"verdict": "does not compile", "why": f"{unit}: {o}"})
        self.link((self.base_objects | built).values(), folder / "changed.so")
        for left in (1, 0):
            code, found, why = self.measured(folder / "changed.so")
            if code == 0:
                return self.note(entry | {"verdict": "measured", "cases": found})
            if code in (-signal.SIGTERM, -signal.SIGKILL, -signal.SIGINT):
                raise SystemExit("stopped: run again to go on")  # by somebody, not by the kernel
            if not self.trusted:
                raise SystemExit(f"{name}: the measuring failed, which says nothing of the kernel: {why}")
        return self.note(entry | {"verdict": "crashes", "cases": found, "why": why})

    def measured(self, changed):
        """measure.py's exit code, what it found and what it said of a failure."""
        try:
            ran = subprocess.run([sys.executable, HERE / "measure.py", self.base_so, changed, self.out / "cases.json"],
                                 capture_output=True, text=True, timeout=HANGS_S)
        except subprocess.TimeoutExpired:
            return 1, [], f"no end after {HANGS_S} s"
        found = [json.loads(line) for line in ran.stdout.splitlines() if line.startswith("{")]
        return ran.returncode, found, ran.stderr[-1500:]

    def note(self, entry):
        self.known[entry["key"]] = entry
        with self.log.open("a") as f:
            f.write(json.dumps(entry) + "\n")
        print(self.line(entry), flush=True)
        return entry

    @staticmethod
    def line(entry):
        text = f"{entry['name']:>28}{' again' if entry['again'] else ''}: "
        if entry["verdict"] != "measured":
            return text + entry["verdict"] + " " + entry.get("why", "")[:300].replace("\n", " ")
        parts = []
        for c in entry["cases"]:
            what = f"{c['base_ms'] / c['ms']:.3f}x" if c["verdict"] == "right" else c["verdict"].upper()
            why = f" ({c['why']})" if "why" in c else f" (off by {c['far']:.1e})" if c["verdict"] == "wrong" else ""
            parts.append(f"{c['case']} {what}{why}")
        return text + "; ".join(parts)

    def gains(self, entry):
        """The cases it is clearly faster in, by how much."""
        clear = lambda c: c["base_ms"] / c["ms"] - 1 > max(self.least, c["spread"])
        return {c["case"]: c["base_ms"] / c["ms"] for c in entry.get("cases", []) if c["verdict"] == "right" and clear(c)}

    @staticmethod
    def sound(entry):
        return entry["verdict"] == "measured" and all(c["verdict"] != "wrong" for c in entry["cases"])

    @staticmethod
    def step_ms(entry, which):
        """Milliseconds of all of a step's calls; a case refused is the present kernel's."""
        total = 0.0
        for c in entry["cases"]:
            if c["verdict"] == "right":
                total += c["weight"] * (min(c["ms"], c["base_ms"]) if which == "ms" else c["base_ms"])
        return total


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("kernel", choices=list(CASES))
    p.add_argument("--out", required=True)
    p.add_argument("--captured", help="folder of `attunellm profile --capture`")
    p.add_argument("--minutes", type=float, default=600, help="begin no version after so long")
    p.add_argument("--kernels", default=KERNELS)
    p.add_argument("--only", help="names of versions, with commas between them")
    args = p.parse_args(argv)
    lab = Lab(args)
    print(f"{args.kernel}: {len(lab.cases)} cases, state {lab.state}", flush=True)
    lab.base()
    try:
        # What the checks are there for: a right answer, a wrong one, a write too far.
        for name, edits, wanted in variants.CONTROLS[args.kernel]:
            entry = lab.run(name, edits)
            got = {c["verdict"] for c in entry.get("cases", [])}
            if got != {wanted}:
                raise SystemExit(f"the control `{name}` is {got or entry['verdict']}, not {wanted}: nothing here can be trusted")
            if not edits:
                lab.trusted = True
                lab.least = max(LEAST, SELF * max(abs(c["base_ms"] / c["ms"] - 1) for c in entry["cases"]))
                print(f"the present kernel beside itself: a version has to gain {lab.least:.1%}")
        chosen = [v for v in variants.VERSIONS[args.kernel] if not args.only or v[0] in args.only.split(",")]
        entries = [(name, edits, lab.run(name, edits)) for name, edits in chosen]
        faster = [(n, e, entry) for n, e, entry in entries if lab.sound(entry) and lab.gains(entry)]
        # Once more: with so many tries some look faster by chance.
        faster = [(n, e, lab.run(n, e, again=1)) for n, e, _ in faster]
        faster = [(n, e, entry) for n, e, entry in faster if lab.sound(entry) and lab.gains(entry)]
        faster.sort(key=lambda v: lab.step_ms(v[2], "ms") / lab.step_ms(v[2], "base_ms"))
        best = faster[:1]
        for n, e, _ in faster[1:]:
            name, edits, before = best[0]
            both = lab.run(f"{name} + {n}", edits + e)
            if lab.sound(both) and lab.step_ms(both, "ms") < (1 - lab.least) * lab.step_ms(before, "ms"):
                best = [(f"{name} + {n}", edits + e, both)]
    except TimeoutError:
        print("OUT OF TIME: run again to go on")
        return
    print("\nFASTER AND RIGHT, twice:" if faster else "\nNOTHING IS CLEARLY FASTER")
    for n, _, entry in faster:
        print("  " + n + ": " + ", ".join(f"{case} {g:.3f}x" for case, g in lab.gains(entry).items()))
    for n, _, entry in best:
        a, b = lab.step_ms(entry, "base_ms"), lab.step_ms(entry, "ms")
        print(f"BEST: {n}: {a:.1f} -> {b:.1f} ms of these calls a step ({a / b:.3f}x), each case by the faster of the two")
    print("LAB_DONE", args.kernel)


if __name__ == "__main__":
    main()
