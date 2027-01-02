#!/usr/bin/env python3
"""Whether a model really sees, hears, embeds and writes as it should, beside
other engines: each server is started in turn and asked the same.

    python tools/senses.py --out e2b.json --see 20 --hear jfk.wav --said "And so my fellow Americans ..." \\
        --engine "attunellm=attunellm serve google/gemma-4-E2B-it --port {port}" \\
        --engine "vllm=vllm serve google/gemma-4-E2B-it --port {port}"

--see N     N pictures drawn here: a number to read, or a shape and its colour
--hear FILE a clip, and --said the words in it
--transcribe FILE  the same clip, through the transcription route
--embed     vectors of twelve texts; how close those of two engines are
--write DIR greedy completions, against transformers' on the CPU for the model
            in DIR (a T5Gemma)

Needs Pillow for --see, and torch and transformers for --write.
"""

import argparse
import base64
import io
import json
import math
import os
import random
import re
import sys
import time
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from compare import post, started, stop  # noqa: E402

COLOURS = {"red": (220, 30, 30), "green": (20, 150, 60), "blue": (30, 70, 220), "yellow": (250, 215, 30), "black": (15, 15, 15)}
SHAPES = ("circle", "square", "triangle")
TEXTS = ["The cat sat on the mat.", "A kitten rests on a rug.", "Stock prices fell sharply on Monday.",
         "How do I reset my password?", "I forgot my login details.", "The recipe needs two eggs and some flour.",
         "Water boils at 100 degrees Celsius at sea level.", "Le train part à huit heures.", "def add(a, b): return a + b",
         "Photosynthesis turns light into chemical energy.", "What is the capital of Japan?", "Tokyo is Japan's capital city."]
STARTS = ["The capital of France is", "Once upon a time there was", "Water is made of", "The best way to learn a language is",
          "In 1969 the first"]


def picture(i):
    """Picture `i` as PNG, what to ask about it, and the words its answer must have."""
    from PIL import Image, ImageDraw, ImageFont

    r = random.Random(i)
    image = Image.new("RGB", (448, 448), (255, 255, 255))
    draw = ImageDraw.Draw(image)
    if i % 2 == 0:
        number = str(r.randrange(100, 1000))
        draw.text((r.randrange(40, 120), r.randrange(80, 220)), number, fill=(20, 20, 20), font=ImageFont.load_default(150))
        ask, words = "Which number is written in this picture? Answer with the number alone.", [number]
    else:
        shape, colour = r.choice(SHAPES), r.choice(list(COLOURS))
        x, y, side = r.randrange(40, 160), r.randrange(40, 160), 220
        if shape == "circle":
            draw.ellipse((x, y, x + side, y + side), fill=COLOURS[colour])
        elif shape == "square":
            draw.rectangle((x, y, x + side, y + side), fill=COLOURS[colour])
        else:
            draw.polygon([(x + side // 2, y), (x, y + side), (x + side, y + side)], fill=COLOURS[colour])
        ask, words = "Which shape is in this picture, and what colour is it? Answer with two words.", [shape, colour]
    out = io.BytesIO()
    image.save(out, "PNG")
    return base64.b64encode(out.getvalue()).decode(), ask, words


def said_in(text):
    return re.findall(r"[a-z0-9]+", text.lower())


def chat(url, model, parts, tokens):
    body = {"model": model, "messages": [{"role": "user", "content": parts}], "max_tokens": tokens, "temperature": 0.0,
            "chat_template_kwargs": {"enable_thinking": False}}
    with post(url + "/v1/chat/completions", body, 600) as r:
        return json.load(r)["choices"][0]["message"].get("content") or ""


def see(url, model, n):
    right, wrong = 0, []
    for i in range(n):
        data, ask, words = picture(i)
        parts = [{"type": "image_url", "image_url": {"url": "data:image/png;base64," + data}}, {"type": "text", "text": ask}]
        answer = chat(url, model, parts, 48)
        good = all(w in said_in(answer) for w in words)
        right += good
        if not good:
            wrong.append(f"{' '.join(words)}: {answer[:80]}")
    return {"right": right, "asked": n, "wrong": wrong}


def hear(url, model, clip, said):
    with open(clip, "rb") as f:
        data = base64.b64encode(f.read()).decode()
    parts = [{"type": "input_audio", "input_audio": {"data": data, "format": "wav"}},
             {"type": "text", "text": "Write down what is said in this clip, word for word, and nothing else."}]
    answer = chat(url, model, parts, 128)
    left, right = said_in(answer), 0
    for word in said_in(said):
        if word in left:
            left.remove(word)
            right += 1
    return {"right": right, "asked": len(said_in(said)), "heard": answer[:300]}


def write_down(url, model, clip, said):
    """The clip through /v1/audio/transcriptions, as OpenAI's clients send it."""
    with open(clip, "rb") as f:
        data = f.read()
    edge, head = "----attune", "Content-Disposition: form-data; name="
    fields = [f'--{edge}\r\n{head}"{k}"\r\n\r\n{v}\r\n' for k, v in (("model", model), ("language", "en"), ("temperature", "0"))]
    body = "".join(fields).encode() + f'--{edge}\r\n{head}"file"; filename="a.wav"\r\nContent-Type: audio/wav\r\n\r\n'.encode()
    body += data + f"\r\n--{edge}--\r\n".encode()
    ask = urllib.request.Request(url + "/v1/audio/transcriptions", body, {"Content-Type": f"multipart/form-data; boundary={edge}"})
    begin = time.time()
    with urllib.request.urlopen(ask, timeout=600) as answer:
        text = json.load(answer)["text"]
    left, right = said_in(text), 0
    for word in said_in(said):
        if word in left:
            left.remove(word)
            right += 1
    return {"right": right, "asked": len(said_in(said)), "heard": text[:300], "seconds": round(time.time() - begin, 2)}


def embed(url, model):
    with post(url + "/v1/embeddings", {"model": model, "input": TEXTS}, 600) as r:
        return [d["embedding"] for d in sorted(json.load(r)["data"], key=lambda d: d["index"])]


def write(url, model):
    out = []
    for start in STARTS:
        with post(url + "/v1/completions", {"model": model, "prompt": start, "max_tokens": 24, "temperature": 0.0}, 600) as r:
            out.append(json.load(r)["choices"][0]["text"])
    return out


def by_transformers(folder):
    import torch
    import transformers

    words = transformers.AutoTokenizer.from_pretrained(folder)
    model = transformers.AutoModelForSeq2SeqLM.from_pretrained(folder, dtype=torch.float32).eval()
    out = []
    for start in STARTS:
        new = model.generate(**words(start, return_tensors="pt"), max_new_tokens=24, do_sample=False)[0]
        out.append(words.decode(new, skip_special_tokens=True))
    return out


def closeness(a, b):
    """The smallest cosine of two lists of vectors, pair by pair."""
    def cosine(x, y):
        return sum(p * q for p, q in zip(x, y)) / math.sqrt(sum(p * p for p in x) * sum(q * q for q in y))

    return min(map(cosine, a, b))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--engine", action="append", default=[], metavar="NAME=COMMAND")
    p.add_argument("--name")
    p.add_argument("--out", required=True)
    p.add_argument("--port", type=int, default=8123)
    p.add_argument("--patience", type=float, default=1500)
    p.add_argument("--see", type=int, default=0)
    p.add_argument("--hear")
    p.add_argument("--said", default="")
    p.add_argument("--transcribe")
    p.add_argument("--embed", action="store_true")
    p.add_argument("--write", metavar="DIR")
    args = p.parse_args()
    run = {"name": args.name or os.path.basename(args.out).removesuffix(".json"), "engines": {}}
    vectors, texts = {}, {}
    for spec in args.engine:
        name, _, how = spec.partition("=")
        print(f"== {name}", flush=True)
        server, result = None, {}
        try:
            server, url, model, _ = started(how, args.port, f"{args.out}.{name}.log", args.patience)
            if args.see:
                result["see"] = see(url, model, args.see)
            if args.hear:
                result["hear"] = hear(url, model, args.hear, args.said)
            if args.transcribe:
                result["transcribe"] = write_down(url, model, args.transcribe, args.said)
            if args.embed:
                vectors[name] = embed(url, model)
                result["embeds"] = len(vectors[name][0])
            if args.write:
                texts[name] = write(url, model)
        except Exception as e:  # noqa: BLE001 - one engine's failure is a result, not the end
            result["error"] = f"{type(e).__name__}: {e}"
            if hasattr(e, "read"):
                result["error"] += " " + e.read().decode(errors="replace")[:300]
        finally:
            if server:
                stop(server)
        run["engines"][name] = result
        print(json.dumps(result)[:1500], flush=True)
    for name, v in vectors.items():
        if name != "attunellm" and "attunellm" in vectors:
            run["engines"]["attunellm"][f"close to {name}"] = round(closeness(vectors["attunellm"], v), 5)
    if args.write and "attunellm" in texts:
        want = by_transformers(args.write)
        same = [a == b for a, b in zip(texts["attunellm"], want)]
        run["engines"]["attunellm"]["write"] = {"right": sum(same), "asked": len(same), "ours": texts["attunellm"], "transformers": want}
    with open(args.out, "w") as f:
        json.dump(run, f, indent=1)
    print(json.dumps(run["engines"].get("attunellm"))[:1500])
    return 0 if "error" not in run["engines"].get("attunellm", {"error": ""}) else 1


if __name__ == "__main__":
    sys.exit(main())
