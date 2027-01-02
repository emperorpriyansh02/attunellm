#!/usr/bin/env python3
"""Copies published models without their weights, for `tests/published.rs`.

    python3 tools/published_headers.py <folder> Qwen/Qwen3.8-27B unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_M/ ...

Each model becomes a folder with its config.json and its weight files, of
which only the headers (and the integers, which are constants a model checks)
are fetched from Hugging Face; the rest is a hole that takes no room on the
disk. After a colon stands a part of the paths of the GGUF files wanted, all
of one model. A GPTQ checkpoint's order of groups (`g_idx`) is not copied, and
the test then takes it for one it cannot read.
"""

import concurrent.futures
import json
import os
import re
import struct
import sys
import urllib.error
import urllib.request

HUB = "https://huggingface.co"
GGUF_HEAD = 26 << 20  # room for the metadata with its tokenizer
GGUF_REST = 1 << 20  # and for that of a model's other files, its towers' too


def fetch(url, first=None, last=None):
    """The bytes from `first` to `last` of a file, and the length of all."""
    ask = {"Range": f"bytes={first}-{last}"} if last is not None else {}
    with urllib.request.urlopen(urllib.request.Request(url, headers=ask), timeout=60) as r:
        return r.read(), int(r.headers.get("Content-Range", "/0").split("/")[1])


def with_a_hole(path, head, size):
    with open(path, "wb") as f:
        f.write(head)
        f.truncate(max(size, len(head)))


def safetensors(url, path):
    length, size = fetch(url, 0, 7)
    start = 8 + struct.unpack("<Q", length)[0]
    head, _ = fetch(url, 0, start - 1)
    with_a_hole(path, head, size)
    # The constants of a model's hashing and the like: small, and beside each
    # other in the file, so that one request brings many.
    small = sorted(t["data_offsets"] for t in json.loads(head[8:]).values()
                   if t.get("dtype") in ("I64", "I32") and t["data_offsets"][1] - t["data_offsets"][0] < 4 << 20)
    runs = []
    for at, end in small:
        if runs and at - runs[-1][1] < 65536:
            runs[-1][1] = end
        else:
            runs.append([at, end])
    for at, end in runs:
        with open(path, "r+b") as f:
            f.seek(start + at)
            f.write(fetch(url, start + at, start + end - 1)[0])


def copy(folder, model):
    repo, _, files = model.partition(":")
    base = f"{HUB}/{repo}/resolve/main"
    out = os.path.join(folder, model.replace("/", "__", 1).replace(":", "@").strip("/").replace("/", "_"))
    os.makedirs(out, exist_ok=True)
    if files:
        tree = json.loads(fetch(f"{HUB}/api/models/{repo}/tree/main?recursive=true")[0])
        names = sorted(f["path"] for f in tree if files in f["path"] and f["path"].endswith(".gguf"))
        for name in names:
            part = re.search(r"-(?!00001)\d{5}-of-\d{5}\.gguf$|mmproj", name)
            head, size = fetch(f"{base}/{name}", 0, (GGUF_REST if part else GGUF_HEAD) - 1)
            with_a_hole(os.path.join(out, os.path.basename(name)), head, size)
        return len(names)
    try:
        config, stem, text = "config.json", "model", fetch(f"{base}/config.json")[0]
    except urllib.error.HTTPError as e:
        if e.code != 404:
            raise
        # Mistral's own format.
        config, stem, text = "params.json", "consolidated", fetch(f"{base}/params.json")[0]
    with open(os.path.join(out, config), "wb") as f:
        f.write(text)
    index = f"{stem}.safetensors.index.json"
    try:
        text, _ = fetch(f"{base}/{index}")
        names = sorted(set(json.loads(text)["weight_map"].values()))
        with open(os.path.join(out, index), "wb") as f:
            f.write(text)
    except urllib.error.HTTPError:
        names = [f"{stem}.safetensors"]
    for name in names:
        safetensors(f"{base}/{name}", os.path.join(out, name))
    return len(names)


def main():
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    folder, models = sys.argv[1], sys.argv[2:]
    failed = False
    with concurrent.futures.ThreadPoolExecutor(8) as pool:
        for model, done in [(m, pool.submit(copy, folder, m)) for m in models]:
            try:
                files = done.result()
                failed |= files == 0
                print(f"{model}: {files} files", flush=True)
            except (OSError, ValueError) as e:
                failed = True
                print(f"{model}: {type(e).__name__} {e}", flush=True)
    sys.exit(failed)


if __name__ == "__main__":
    main()
