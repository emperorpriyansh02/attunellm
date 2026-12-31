"""Tests of the kernel lab without a GPU: python tools/kernel_lab/test_lab.py

A few lines of C++ stand in for the kernels and g++ for nvcc, so what is
tested is the lab: which versions it takes, and that it goes on where it was
stopped. The guards around the buffers are those of memory.cu. Needs g++ and
numpy."""
import contextlib
import io
import json
import os
import re
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lab
import variants

COMPILER = """\
#!/usr/bin/env python3
import subprocess, sys
args, out, i = sys.argv[1:], ["g++"], 0
while i < len(args):
    a = args[i]
    if a in ("-gencode", "-Xcompiler", "-Xlinker"):
        i += 1
        out += {"-gencode": [], "-Xcompiler": [args[i]], "-Xlinker": ["-Wl," + args[i]]}[a]
    elif a.endswith(".cu"):
        out += ["-x", "c++", a]
    elif not a.startswith("-L") and a != "-lcublas":
        out.append(a)
    i += 1
sys.exit(subprocess.run(out).returncode)
"""

FAKE = """\
#pragma once
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <unistd.h>
#include <vector>
#include <unordered_map>
typedef int cudaError_t; enum { cudaSuccess = 0, cudaMemcpyDeviceToHost = 2, ATL_OVERRUN = 9001 };
static int g_stream;
inline int cudaMalloc(void** p, size_t n) { *p = malloc(n); return 0; }
inline int cudaFree(void* p) { free(p); return 0; }
inline int cudaMemsetAsync(void* p, int v, size_t n, int) { memset(p, v, n); return 0; }
inline int cudaMemset(void* p, int v, size_t n) { memset(p, v, n); return 0; }
inline int cudaStreamSynchronize(int) { return 0; }
inline int cudaMemcpy(void* a, const void* b, size_t n, int) { memcpy(a, b, n); return 0; }
"""

MEMORY = """\
#include "fake.h"
extern "C" {
%s
int atl_free(float* p) { return free_buffer(p); }
int atl_init() { return 0; }
int atl_synchronize() { return 0; }
int atl_copy_bytes(void* a, const void* b, size_t n) { memcpy(a, b, n); return 0; }
}
"""

PRODUCT = """\
#include "fake.h"
constexpr int WORK = 3000;  // microseconds
extern "C" int atl_matmul_p(int code, const void* w, const void* scales, const void* bias, int group, const void* x, int, void* out, int half, int rows, int cols, int outs, int stride) {
    if (half) return 1;
    usleep(WORK);
    const unsigned char* a = (const unsigned char*)w; const unsigned short* b = (const unsigned short*)x; float* o = (float*)out;
    for (int r = 0; r < rows; ++r) for (int i = 0; i < outs; ++i) { float s = 0; for (int c = 0; c < cols; c += 64) s += (a[(i * cols + c) / 2] - 128.0f) * (b[r * cols + c] / 65536.0f - 0.5f); o[(size_t)r * stride + i] = s; }
    return 0;
}
"""

P = "packed.cu"
START = "    if (half) return 1;\n"
SLEEP = "    usleep(WORK);\n"


def work(microseconds):
    return [(P, "constexpr int WORK = 3000;", f"constexpr int WORK = {microseconds};")]


VERSIONS = [
    ("faster", work(2000)),
    ("slower", work(4000)),
    ("the same", [(P, "// microseconds", "// us")]),
    ("wrong and faster", work(1000) + [(P, "- 128.0f", "- 127.0f")]),
    ("does not compile", [(P, "float s = 0;", "float s = oops;")]),
    ("does not fit", [(P, "nothing like this", "")]),
    ("crashes", [(P, START, "    abort();\n")]),
    ("less to do", [(P, SLEEP, "    usleep(WORK * 8 / 10);\n")]),
    ("a header", [("fake.h", "#pragma once", "#pragma once\n// changed")]),
    ("writes its input", [(P, SLEEP, "    usleep(WORK / 2); ((unsigned char*)x)[1] ^= 1;\n")]),
]
CONTROLS = [
    ("the present kernel", [], "right"),
    ("the last output left out", [(P, START, START + "    outs -= 1;\n")], "wrong"),
    ("a write past the end", [(P, START, START + "    memset((char*)out + (size_t)rows * stride * 4, 1, 4);\n")], "wrong"),
]
CASE = dict(code=9, group=32, x_half=1, out_half=0)
CASES = [dict(CASE, name="wide", outs=128, cols=256, rows=64, weight=2), dict(CASE, name="deep", outs=64, cols=512, rows=32, weight=1)]


class TheLab(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        self.dir = Path(self.folder.name)
        kernels = self.dir / "kernels"
        kernels.mkdir()
        memory = (lab.KERNELS / "memory.cu").read_text()
        guards = memory[memory.index("// Guarded buffers by their address"):memory.index("int atl_alloc(float** out, size_t n)")]
        for name, text in (("fake.h", FAKE), ("memory.cu", MEMORY % guards), ("packed.cu", PRODUCT),
                           ("attention.cu", '#include "fake.h"\nextern "C" int atl_paged_attention() { return 0; }\n')):
            (kernels / name).write_text(text)
        compiler = self.dir / "nvcc"
        compiler.write_text(COMPILER)
        compiler.chmod(0o755)
        self.put(os.environ, "NVCC", str(compiler))
        self.put(lab.CASES, "matmul", CASES)
        self.put(variants.VERSIONS, "matmul", VERSIONS)
        self.put(variants.CONTROLS, "matmul", CONTROLS)
        self.kernels = kernels

    def put(self, where, key, value):
        before = where.get(key)
        where[key] = value
        self.addCleanup(lambda: where.pop(key) if before is None else where.__setitem__(key, before))

    def run_lab(self, *more):
        said = io.StringIO()
        with contextlib.redirect_stdout(said):
            lab.main(["matmul", "--out", str(self.dir / "out"), "--kernels", str(self.kernels), *more])
        return said.getvalue()

    def entries(self):
        lines = (self.dir / "out/matmul/results.jsonl").read_text().splitlines()
        return [json.loads(line) for line in lines]

    def test_it_keeps_what_is_faster_and_right_and_nothing_else(self):
        said = self.run_lab()
        verdicts = {e["name"]: {c["verdict"] for c in e.get("cases", [])} or e["verdict"] for e in self.entries()}
        self.assertEqual(verdicts["wrong and faster"], {"wrong"})
        self.assertEqual(verdicts["writes its input"], {"wrong"})
        self.assertEqual(verdicts["does not compile"], "does not compile")
        self.assertEqual(verdicts["does not fit"], "does not fit")
        self.assertEqual(verdicts["crashes"], "crashes")
        kept = said[said.index("FASTER AND RIGHT"):]
        names = re.findall(r"^  ([a-z ]+):", kept, re.M)
        self.assertEqual(names[:2], ["faster", "less to do"])
        self.assertLessEqual(set(names[2:]), {"the same", "a header"})  # a busy machine's chance
        self.assertIn("BEST: faster", kept)
        self.assertIn("LAB_DONE", kept)

    def test_it_goes_on_where_it_was_stopped(self):
        self.assertIn("OUT OF TIME", self.run_lab("--minutes", "0"))
        log = self.dir / "out/matmul/results.jsonl"
        self.run_lab("--only", "slower")
        before = self.entries()
        with log.open("a") as f:
            f.write('{"state": "half a li\n')
        said = self.run_lab("--only", "slower,the same")
        log.write_text("".join(line + "\n" for line in log.read_text().splitlines() if "half a li" not in line))
        after = self.entries()
        self.assertEqual(after[:len(before)], before)
        self.assertEqual([e["name"] for e in after[len(before):]], ["the same"])
        self.assertIn("NOTHING IS CLEARLY FASTER", said)

    def test_a_run_that_somebody_stops_is_no_verdict(self):
        self.put(variants.VERSIONS, "matmul", [("stopped", [(P, START, "    raise(SIGTERM);\n"), ("fake.h", "#pragma once", "#pragma once\n#include <signal.h>")])])
        with self.assertRaises(SystemExit) as stopped:
            self.run_lab()
        self.assertIn("run again to go on", str(stopped.exception))
        self.assertNotIn("stopped", [e["name"] for e in self.entries()])

    def test_a_machine_that_cannot_measure_is_no_verdict(self):
        memory = self.kernels / "memory.cu"
        memory.write_text(memory.read_text().replace("int atl_init() { return 0; }", "int atl_init() { return 100; }"))
        with self.assertRaises(SystemExit) as stopped:
            self.run_lab()
        self.assertIn("says nothing of the kernel", str(stopped.exception))
        self.assertFalse((self.dir / "out/matmul/results.jsonl").exists())

    def test_a_check_that_misses_its_fault_stops_everything(self):
        self.put(variants.CONTROLS, "matmul", [("no fault", [(P, "// microseconds", "// us")], "wrong")])
        with self.assertRaises(SystemExit) as stopped:
            self.run_lab()
        self.assertIn("nothing here can be trusted", str(stopped.exception))


class TheVersions(unittest.TestCase):
    def test_every_version_fits_the_kernels_as_they_are(self):
        for kernel in variants.VERSIONS:
            for name, edits, *_ in variants.VERSIONS[kernel] + variants.CONTROLS[kernel]:
                files = {}
                for file, old, new in edits:
                    text = files.get(file) or (lab.KERNELS / file).read_text()
                    self.assertEqual(text.count(old), 1, f"{kernel}, {name}: {old[:80]!r}")
                    files[file] = text.replace(old, new)


if __name__ == "__main__":
    unittest.main()
