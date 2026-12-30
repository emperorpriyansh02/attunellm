"""A short chat, then with "long" one that nearly fills a context:
python l4_memory.py URL MODEL CONTEXT short|long.
Its words are the same for every engine; a number stands near their start."""
import json
import random
import sys
import time
import urllib.request

URL, MODEL, CONTEXT = sys.argv[1], sys.argv[2], int(sys.argv[3])
if CONTEXT == 0:
    CONTEXT = json.load(urllib.request.urlopen(URL + "/v1/models"))["data"][0]["max_model_len"]
WORDS = ("river mountain cloud engine garden market window silver orange paper village teacher number history planet "
         "music bridge forest letter summer doctor station winter city farmer ocean island signal yellow camera").split()


def chat(messages, tokens):
    body = {"model": MODEL, "messages": messages, "max_tokens": tokens, "temperature": 0, "stream": True,
            "reasoning_effort": "none", "stream_options": {"include_usage": True}}
    request = urllib.request.Request(URL + "/v1/chat/completions", json.dumps(body).encode(),
                                     {"Content-Type": "application/json"})
    start, first, usage, said = time.time(), None, {}, ""
    with urllib.request.urlopen(request, timeout=3000) as reply:
        for line in reply:
            if not line.startswith(b"data:") or b"[DONE]" in line:
                continue
            event = json.loads(line[5:])
            usage = event.get("usage") or usage
            for choice in event.get("choices", []):
                text = (choice["delta"].get("content") or "") + (choice["delta"].get("reasoning") or "")
                if text:
                    first = first or time.time()
                    said += text
    end = time.time()
    first = first or end
    return said, usage, first - start, (usage["completion_tokens"] - 1) / max(end - first, 1e-9)


chat([{"role": "user", "content": "Say hello."}], 8)  # loads the model
for _ in range(2):
    ask = "Write 200 words about how a bridge is built."
    said, usage, first, speed = chat([{"role": "user", "content": ask}], 200)
    print(f"SHORT {MODEL}: context {CONTEXT}, first token {first:.2f} s, then {speed:.1f} tokens/s: {said[:60]!r}", flush=True)
if sys.argv[4] != "long":
    sys.exit()
r = random.Random(15)
make = lambda n: [r.choice(WORDS) for _ in range(n)]
each = chat([{"role": "user", "content": " ".join(make(3000))}], 1)[1]["prompt_tokens"] / 3000
text, secret = make(int((CONTEXT - 1500) / each)), str(r.randint(1000000, 9999999))
text.insert(len(text) // 50, f". The secret number is {secret}. ")
talk = [{"role": "user", "content": " ".join(text) + "\n\nWhat is the secret number? Then describe the text in 60 words."}]
for ask in (None, "Write the secret number once more, then three sentences about bridges."):
    if ask:
        talk.append({"role": "user", "content": ask})
    said, usage, first, speed = chat(talk, 200)
    talk.append({"role": "assistant", "content": said})
    n = usage["prompt_tokens"]
    print(f"LONG {MODEL}: {n} tokens, first token {first:.1f} s, then {speed:.1f} tokens/s, "
          f"found {secret in said.replace(',', '')}: {said[:90]!r}", flush=True)
