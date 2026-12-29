"""The licences of the libraries built into the engine, for its package.

    python tools/third_party.py python/THIRD_PARTY_LICENSES.txt

Reads what cargo has downloaded, so build the engine first.
"""

import json
import pathlib
import subprocess
import sys

args = ["cargo", "metadata", "--format-version", "1", "--features", "attunellm-cli/cuda", "--filter-platform", "x86_64-unknown-linux-gnu"]
data = json.loads(subprocess.run(args, check=True, capture_output=True, text=True).stdout)
packages = {p["id"]: p for p in data["packages"]}
nodes = {n["id"]: n for n in data["resolve"]["nodes"]}

# What the command links, not what tests and builds use.
todo = [i for i in data["workspace_members"] if packages[i]["name"] == "attunellm-cli"]
linked = set(todo)
while todo:
    for dep in nodes[todo.pop()]["deps"]:
        if dep["pkg"] not in linked and any(k["kind"] is None for k in dep["dep_kinds"]):
            linked.add(dep["pkg"])
            todo.append(dep["pkg"])

out, bare = [], []
for p in sorted((packages[i] for i in linked - set(data["workspace_members"])), key=lambda p: (p["name"], p["version"])):
    folder = pathlib.Path(p["manifest_path"]).parent
    texts = sorted(f for f in folder.iterdir() if f.is_file() and f.name.upper().startswith(("LICENSE", "LICENCE", "COPYING", "NOTICE", "UNLICENSE")))
    if not texts:
        bare.append(p["name"])
    head = f"{p['name']} {p['version']}: {p['license'] or 'see below'}\n{p['repository'] or ''}"
    out.append("\n\n".join([head, *(f.read_text(errors="replace").strip() for f in texts)]))
intro = (
    "AttuneLLM's engine contains these libraries, each under its own licence,\n"
    "and NVIDIA's CUDA runtime, under the CUDA Toolkit End User License Agreement\n"
    "(https://docs.nvidia.com/cuda/eula/). The sources of those under MPL-2.0 are\n"
    "at the addresses given, unchanged.\n"
)
line = "\n\n" + "=" * 78 + "\n\n"
pathlib.Path(sys.argv[1]).write_text(line.join([intro, *out]) + "\n")
print(len(out), "libraries;", "no licence file in", ", ".join(bare) or "none")
