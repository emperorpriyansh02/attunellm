"""Chats with tools, as transformers renders them with each model's own template.

make_chat_tools.py <out dir> <name>=<template file>,<bos>,<eos> ...

Writes <out>/<name>.jinja (the template, with today's date fixed so that the
answer stays the same) and <out>/cases.json: the tools, the chats, and for each
template every chat's prompt, or null where the template refuses that chat.
Needs transformers.
"""
import json
import re
import sys
from datetime import datetime

from transformers.utils.chat_template_utils import render_jinja_template

TOOLS = [
    {"type": "function", "function": {
        "name": "get_weather", "description": "Today's weather in a city, <b>in short</b> & plain – é",
        "parameters": {"type": "object", "properties": {
            "city": {"type": "string", "description": "The city's name"},
            "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]},
            "days": {"type": "integer", "default": 1}, "scale": {"type": "number", "maximum": 1.5}},
            "required": ["city"]}}},
    {"type": "function", "function": {
        "name": "book", "description": "Book seats",
        "parameters": {"type": "object", "properties": {
            "seats": {"type": "array", "items": {"type": "integer"}},
            "who": {"type": "object", "properties": {"name": {"type": "string"}}},
            "window": {"type": "boolean"}}, "required": []}}},
]


def call(id, name, **arguments):
    return {"id": id, "type": "function", "function": {"name": name, "arguments": arguments}}


ASK = {"role": "user", "content": "What is the weather in Paris?"}
ONE = [ASK, {"role": "assistant", "content": "", "tool_calls": [call("abcdef123", "get_weather", city="Paris", days=2)]},
       {"role": "tool", "tool_call_id": "abcdef123", "name": "get_weather", "content": '{"temp": 21.5, "sky": "clear"}'}]
TWO = [{"role": "system", "content": "Be brief."}, ASK,
       {"role": "assistant", "content": "Let me look.", "tool_calls": [
           call("abcdef123", "get_weather", city="Paris"),
           call("ghijkl456", "book", seats=[1, 2], who={"name": "Zoé <x>"}, window=True)]},
       {"role": "tool", "tool_call_id": "abcdef123", "name": "get_weather", "content": "sunny"},
       {"role": "tool", "tool_call_id": "ghijkl456", "name": "book", "content": "done"}]
CASES = {
    "plain": ([ASK], None, {}),
    "tools": ([ASK], TOOLS, {}),
    "system_and_tools": ([{"role": "system", "content": "Be brief."}, ASK], TOOLS, {}),
    "result": (ONE, TOOLS, {}),
    "two_calls": (TWO, TOOLS, {}),
    "after": (ONE + [{"role": "assistant", "content": "21.5 degrees."}, {"role": "user", "content": "And Rome?"}], TOOLS, {}),
    "thinking": ([ASK], TOOLS, {"enable_thinking": True}),
    "not_thinking": ([ASK], TOOLS, {"enable_thinking": False}),
    "little_thinking": ([ASK], None, {"enable_thinking": True, "reasoning_effort": "low"}),
    "thoughts": ([ASK, {"role": "assistant", "reasoning_content": "Paris, so France.\n", "content": "Sunny."},
                  {"role": "user", "content": "And Rome?"}], None, {}),
}

out, models = sys.argv[1], sys.argv[2:]
models_out = {}
for model in models:
    name, rest = model.split("=", 1)
    path, bos, eos = rest.split(",")
    template = open(path, encoding="utf-8").read()
    template = re.sub(r"strftime_now\((['\"])(.*?)\1\)",
                      lambda m: f"'{datetime(2026, 12, 26).strftime(m[2])}'", template)
    open(f"{out}/{name}.jinja", "w", encoding="utf-8").write(template)
    prompts = {}
    for case, (messages, tools, kwargs) in CASES.items():
        try:
            prompts[case] = render_jinja_template(
                [messages], tools=tools, chat_template=template, add_generation_prompt=True,
                bos_token=bos, eos_token=eos, **kwargs)[0][0]
        except Exception as e:
            print(name, case, "refused:", str(e)[:90])
            prompts[case] = None
    models_out[name] = {"bos": bos, "eos": eos, "prompts": prompts}
chats = {case: {"messages": m, "tools": bool(t), "kwargs": k} for case, (m, t, k) in CASES.items()}
json.dump({"tools": TOOLS, "chats": chats, "models": models_out},
          open(f"{out}/cases.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print(len(models_out) * len(chats), "prompts")
