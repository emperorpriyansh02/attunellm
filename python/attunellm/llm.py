"""Answers to many prompts from Python, with vLLM's names."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from typing import Any, Optional, Union

from .server import Server

# More would wait in the engine's queue all the same.
AT_ONCE = 256


@dataclass
class SamplingParams:
    """How tokens are picked. What is None is left to the engine."""

    max_tokens: Optional[int] = 16
    temperature: Optional[float] = 1.0
    top_p: Optional[float] = None
    top_k: Optional[int] = None
    min_p: Optional[float] = None
    n: Optional[int] = None
    seed: Optional[int] = None
    stop: Union[str, list[str], None] = None
    stop_token_ids: Optional[list[int]] = None
    ignore_eos: bool = False
    min_tokens: Optional[int] = None
    presence_penalty: Optional[float] = None
    frequency_penalty: Optional[float] = None
    repetition_penalty: Optional[float] = None
    logprobs: Optional[int] = None
    # As the OpenAI API has it: {"type": "json_schema", "json_schema": {...}}.
    response_format: Optional[dict] = None

    def body(self):
        return {k: v for k, v in asdict(self).items() if v is not None and v is not False}


@dataclass
class CompletionOutput:
    index: int
    text: str
    finish_reason: Optional[str]
    logprobs: Any = None
    tool_calls: list = field(default_factory=list)


@dataclass
class RequestOutput:
    prompt: Any
    outputs: list[CompletionOutput]
    prompt_tokens: int
    completion_tokens: int


class LLM:
    """A model, loaded and ready. `options` are those of `attunellm serve`:
    `max_context=8192`, `precision="f16"`, `draft_model="..."`."""

    def __init__(self, model, **options):
        self.server = Server(model, **options)

    def generate(self, prompts, sampling_params=None):
        """Each prompt's continuation, in the prompts' order. A prompt is a
        text or a list of token ids."""
        one = isinstance(prompts, str) or (prompts and isinstance(prompts[0], int))
        prompts = [prompts] if one else list(prompts)
        return self._all("/v1/completions", "prompt", prompts, sampling_params, {})

    def chat(self, messages, sampling_params=None, tools=None, chat_template_kwargs=None):
        """The model's answer to a conversation ([{"role": ..., "content":
        ...}, ...]), or to each of a list of them."""
        chats = [messages] if messages and isinstance(messages[0], dict) else list(messages)
        extra = {"tools": tools, "chat_template_kwargs": chat_template_kwargs}
        return self._all("/v1/chat/completions", "messages", chats, sampling_params, extra)

    def embed(self, texts):
        """Each text's vector, from an embedding model."""
        texts = [texts] if isinstance(texts, str) else list(texts)
        answer = self.server.post("/v1/embeddings", {"model": self.server.model, "input": texts})
        return [d["embedding"] for d in sorted(answer["data"], key=lambda d: d["index"])]

    def _all(self, path, name, prompts, params, extra):
        params = params if isinstance(params, (list, tuple)) else [params] * len(prompts)
        if len(params) != len(prompts):
            raise ValueError(f"{len(params)} sampling parameters for {len(prompts)} prompts")
        extra = {k: v for k, v in extra.items() if v is not None}

        def ask(prompt, p):
            sampling = (p or SamplingParams()).body()
            if name == "messages" and "logprobs" in sampling:
                sampling.update(logprobs=True, top_logprobs=sampling["logprobs"])
            answer = self.server.post(path, {"model": self.server.model, name: prompt, **sampling, **extra})
            outputs = []
            for c in answer["choices"]:
                message = c.get("message") or {}
                text = message.get("content") if message else c.get("text")
                calls = message.get("tool_calls") or []
                outputs.append(CompletionOutput(c["index"], text or "", c.get("finish_reason"), c.get("logprobs"), calls))
            usage = answer.get("usage") or {}
            return RequestOutput(prompt, outputs, usage.get("prompt_tokens", 0), usage.get("completion_tokens", 0))

        if not prompts:
            return []
        with ThreadPoolExecutor(min(len(prompts), AT_ONCE)) as pool:
            return list(pool.map(ask, prompts, params))

    def close(self):
        self.server.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
