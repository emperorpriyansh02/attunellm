"""One server's longest chat and its thinking levels; see l4_merge.sh."""
import json
import random
import sys
import time
import urllib.request

URL, LONG = sys.argv[1], sys.argv[2] == "long"
WORDS = ("river mountain cloud engine garden market window silver orange paper village teacher number history planet "
         "music bridge forest letter summer doctor station winter city farmer ocean island signal yellow camera").split()


def chat(messages, tokens, **more):
    body = {"model": "m", "messages": messages, "max_tokens": tokens, "temperature": 0, "stream": True,
            "separate_reasoning": True, "stream_options": {"include_usage": True}, **more}
    request = urllib.request.Request(URL + "/v1/chat/completions", json.dumps(body).encode(),
                                     {"Content-Type": "application/json"})
    start, first, usage, said = time.time(), None, {}, {"content": "", "reasoning_content": ""}
    with urllib.request.urlopen(request, timeout=3000) as reply:
        for line in reply:
            if not line.startswith(b"data:") or b"[DONE]" in line:
                continue
            event = json.loads(line[5:])
            usage = event.get("usage") or usage
            for choice in event.get("choices", []):
                for kind in said:
                    text = choice["delta"].get(kind)
                    if text:
                        first = first or time.time()
                        said[kind] += text
    end = time.time()
    first = first or end
    speed = (usage["completion_tokens"] - 1) / max(end - first, 1e-9)
    return said["content"], said["reasoning_content"], usage, f"first token {first - start:.1f} s, then {speed:.1f} tokens/s"


context = json.load(urllib.request.urlopen(URL + "/v1/models"))["data"][0]["max_model_len"]
print("context:", context)
for level in ("none", "low", "high"):
    question = "A baker makes 12 trays of 8 rolls, sells 71 and gives a third of the rest away; how many can still be cut in half?"
    answer, thought, usage, times = chat([{"role": "user", "content": question}], 6000 if context > 9000 else 1500,
                                         reasoning_effort=level)
    print(f"thinking {level}: {usage['completion_tokens']} tokens, {len(thought)} letters of thought, {times}\n    {answer[-160:]!r}", flush=True)
if LONG:
    r = random.Random(15)
    make = lambda n: [r.choice(WORDS) for _ in range(n)]
    each = chat([{"role": "user", "content": " ".join(make(4000))}], 1, reasoning_effort="none")[2]["prompt_tokens"] / 4000
    text, secret = make(int((context - 1200) / each)), str(r.randint(1000000, 9999999))
    text.insert(len(text) // 50, f". The secret number is {secret}. ")
    talk = [{"role": "user", "content": " ".join(text) + "\n\nWhat is the secret number? Then describe the text in 60 words."}]
    for ask in (None, "Write the secret number once more, then a sentence about bridges."):
        if ask:
            talk.append({"role": "user", "content": ask})
        answer, _, usage, times = chat(talk, 300, reasoning_effort="none")
        talk.append({"role": "assistant", "content": answer})
        cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens")
        print(f"{usage['prompt_tokens']} tokens ({cached} kept), found: {secret in answer.replace(',', '')}, {times}\n    {answer[:160]!r}", flush=True)
