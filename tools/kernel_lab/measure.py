"""One changed build of the kernels beside the present one, on one GPU:
python measure.py BASE.so CHANGED.so CASES.json. Prints a JSON line a case.

A case is a call of the engine's C interface (attunellm.h) with made-up inputs
or with those of a real step (`attunellm profile --capture`). The changed
kernel's answers must be the present one's, and it must write nowhere else;
only then are the two timed, in turns."""
import ctypes
import json
import math
import os
import statistics
import sys
import time

import numpy as np

OVERRUN = 9001
# How far an answer may be: of the largest output, and the angle of them all.
FAR, ALIKE = 1e-3, 0.9999
ROUNDS, LAUNCH_S = 10, 0.02

I, Z, F, P = ctypes.c_int, ctypes.c_size_t, ctypes.c_float, ctypes.c_void_p
CALLS = {
    "atl_init": [], "atl_synchronize": [], "atl_guard": [I], "atl_free": [P],
    "atl_alloc_bytes": [P, Z], "atl_copy_bytes": [P, P, Z],
    "atl_matmul_p": [I, P, P, P, I, P, I, P, I, I, I, I, I],
    "atl_paged_attention": [P] * 8 + [I] * 11 + [Z, Z, I, F, F],
}


class Failed(Exception):
    pass


class Kernels:
    def __init__(self, path):
        self.lib = ctypes.CDLL(os.path.abspath(path), mode=os.RTLD_LOCAL | os.RTLD_NOW)
        for name, args in CALLS.items():
            getattr(self.lib, name).argtypes = args
        self("atl_init")

    def __call__(self, name, *args):
        status = getattr(self.lib, name)(*args)
        if status != 0:
            raise Failed(f"{name}: status {status}")


class Memory:
    """Guarded device memory of `kernels`."""

    def __init__(self, kernels):
        self.kernels, self.held = kernels, []
        kernels("atl_guard", 1)

    def room(self, size):
        at = P()
        self.kernels("atl_alloc_bytes", ctypes.byref(at), size)
        self.held.append(at)
        return at

    def upload(self, values):
        values = np.ascontiguousarray(values)
        at = self.room(values.nbytes)
        self.kernels("atl_copy_bytes", at, values.ctypes.data, values.nbytes)
        self.kernels("atl_synchronize")
        return at

    def download(self, at, count, dtype):
        out = np.empty(count, dtype)
        self.kernels("atl_copy_bytes", out.ctypes.data, at, out.nbytes)
        self.kernels("atl_synchronize")
        return out

    def free(self):
        """Whether nothing was written around any of it."""
        found = [self.kernels.lib.atl_free(at) for at in self.held]
        self.held = []
        return all(status == 0 for status in found)


def matmul(case, memory, rng):
    """Weights of random codes: any byte is one, so only the sizes count."""
    rows, cols, outs, group = (case[k] for k in ("rows", "cols", "outs", "group"))
    if "w" in case:
        w = np.fromfile(case["w"], np.uint8)
        x = np.fromfile(case["x"], np.uint8)
        scales_at, bias_at = int(case["scales_at"]), int(case["bias_at"])
    else:
        tiles, groups = -(-outs // 64), cols // group
        codes = rng.integers(0, 256, tiles * 64 * cols // 2, np.uint8)
        largest = 1.0 / math.sqrt(cols)
        if case["code"] == 9:  # Q4_0: an f16 an output and group
            scales = (rng.random(tiles * groups * 64) * largest / 8).astype(np.float16)
            parts, bias_at = [codes, scales.view(np.uint8)], -1
        elif case["code"] == 15:  # Q4_K: two bytes of 6 bits, and two f16s for 256 inputs
            scales = rng.integers(1, 64, tiles * groups * 128, np.uint8)
            wide = (rng.random(tiles * (cols // 256) * 128) * largest / 500).astype(np.float16)
            wide = wide.reshape(-1, 2, 64)
            wide[:, 1] *= -8
            parts, bias_at = [codes, scales, wide.reshape(-1).view(np.uint8)], codes.size + scales.size
        else:
            raise Failed(f"no made-up weights of code {case['code']}")
        w, scales_at = np.concatenate(parts), codes.size
        x = rng.standard_normal(rows * cols).astype(np.float16)
    w, x = memory.upload(w), memory.upload(x)
    kind = np.float16 if case["out_half"] else np.float32
    at = lambda offset: P(w.value + offset) if offset >= 0 else None

    def call(kernels, out):
        kernels("atl_matmul_p", int(case["code"]), w, at(scales_at), at(bias_at), group, x, int(case["x_half"]), out,
                int(case["out_half"]), rows, cols, outs, outs)

    return call, rows * outs, kind


def attention(case, memory, rng):
    """Tensor-prefill for a chunk of a prompt at the end of a text."""
    n = {k: case[k] for k in ("heads", "kv_heads", "dim", "rows", "window")}
    rows, width = n["rows"], n["heads"] * n["dim"]
    if "q" in case:
        parts = [np.fromfile(case[k], t) for k, t in
                 [("q", np.float32), ("k", np.uint8), ("v", np.uint8), ("table", np.uint32), ("lens", np.uint32),
                  ("tiles", np.uint32)]]
        g = {k: case[k] for k in ("page_size", "max_pages", "kernel", "splits", "n_tiles", "tile_rows", "kv_type",
                                  "k_scales_at", "v_scales_at", "scratch", "softcap", "scale")}
    else:
        tokens, page = case["tokens"], 16
        heads = tokens * n["kv_heads"]
        codes = lambda: rng.integers(-127, 128, heads * n["dim"], np.int8).view(np.uint8)
        scales = lambda: (rng.random(heads) / 127 + 1e-3).astype(np.float32).view(np.uint8)
        tiles = [(at, min(64, rows - at)) for at in range(0, rows, 64)]
        parts = [rng.standard_normal(rows * width).astype(np.float32), np.concatenate([codes(), scales()]),
                 np.concatenate([codes(), scales()]), np.tile(np.arange(tokens // page, dtype=np.uint32), rows),
                 np.arange(tokens - rows + 1, tokens + 1, dtype=np.uint32), np.array(tiles, np.uint32).reshape(-1)]
        at = heads * n["dim"]
        g = dict(page_size=page, max_pages=tokens // page, kernel=7, splits=1, n_tiles=len(tiles), tile_rows=64,
                 kv_type=2, k_scales_at=at, v_scales_at=at, scratch=1, softcap=0.0, scale=3 / math.sqrt(n["dim"]))
    held = [memory.upload(p) for p in parts]
    scratch = memory.room(4 * max(int(g["scratch"]), 1))
    ints = [n["heads"], n["kv_heads"], n["dim"], g["page_size"], g["max_pages"], rows, g["kernel"], g["splits"],
            g["n_tiles"], g["tile_rows"], g["kv_type"]]
    rest = [int(g["k_scales_at"]), int(g["v_scales_at"]), int(n["window"]), g["softcap"], g["scale"]]

    def call(kernels, out):
        kernels("atl_paged_attention", *held, scratch, out, *map(int, ints), *rest)

    return call, rows * width, np.float32


def judge(got, want):
    """How far `got` is from `want`: the farthest output, and their angle."""
    got, want = got.astype(np.float64), want.astype(np.float64)
    if not np.isfinite(got).all():
        return math.inf, 0.0
    largest = np.abs(want).max() or 1.0
    angle = got @ want / math.sqrt((got @ got) * (want @ want) or 1.0)
    return float(np.abs(got - want).max() / largest), float(angle)


def timed(call, kernels, out, launches):
    start = time.perf_counter()
    for _ in range(launches):
        call(kernels, out)
    kernels("atl_synchronize")
    return (time.perf_counter() - start) / launches * 1e3


def measure(case, base, changed):
    memory = Memory(base)
    found = {"case": case["name"], "weight": case.get("weight", 1)}
    try:
        make = {"matmul": matmul, "attention": attention}[case["kernel_of"]]
        call, count, kind = make(case, memory, np.random.default_rng(7))
        outs = [memory.room(count * kind().nbytes) for _ in range(2)]
        call(base, outs[0])
        want = memory.download(outs[0], count, kind)
        try:
            call(changed, outs[1])
            changed("atl_synchronize")
        except Failed as e:
            return found | {"verdict": "refused", "why": str(e)}
        found["far"], found["alike"] = judge(memory.download(outs[1], count, kind), want)
        # The present kernel once more: what it reads must be as it was.
        call(base, outs[0])
        same = np.array_equal(memory.download(outs[0], count, kind), want, equal_nan=True)
        if found["far"] > FAR or found["alike"] < ALIKE:
            return found | {"verdict": "wrong"}
        if not same:
            return found | {"verdict": "wrong", "why": "it changed its inputs"}
        both = [(base, outs[0], []), (changed, outs[1], [])]
        launches = max(1, math.ceil(LAUNCH_S * 1e3 / timed(call, base, outs[0], 2)))
        timed(call, changed, outs[1], launches)
        for r in range(ROUNDS):
            for kernels, out, times in both if r % 2 == 0 else both[::-1]:
                times.append(timed(call, kernels, out, launches))
        ms = [statistics.median(times) for _, _, times in both]
        spread = max(statistics.pstdev(times) / statistics.mean(times) for _, _, times in both)
        found |= {"verdict": "right", "base_ms": ms[0], "ms": ms[1], "spread": spread}
    finally:
        whole = memory.free()
        base("atl_guard", 0)
    return found if whole else found | {"verdict": "wrong", "why": "it wrote outside its buffers"}


if __name__ == "__main__":
    base, changed = Kernels(sys.argv[1]), Kernels(sys.argv[2])
    with open(sys.argv[3]) as f:
        for case in json.load(f):
            print(json.dumps(measure(case, base, changed)), flush=True)
