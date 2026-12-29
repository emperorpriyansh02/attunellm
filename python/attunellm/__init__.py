"""AttuneLLM: an LLM inference engine that tunes itself to a model and a GPU.

    from attunellm import LLM, SamplingParams

    llm = LLM("Qwen/Qwen3-4B")
    for out in llm.generate(["The capital of France is"], SamplingParams(max_tokens=20)):
        print(out.outputs[0].text)

On the command line: `attunellm serve MODEL` and `attunellm run MODEL`.
"""

from importlib.metadata import PackageNotFoundError, version

from .llm import LLM, CompletionOutput, RequestOutput, SamplingParams
from .server import EngineError, Server

try:
    __version__ = version("attunellm")
except PackageNotFoundError:  # run from the source folder
    __version__ = "0.0.0"

__all__ = ["LLM", "CompletionOutput", "EngineError", "RequestOutput", "SamplingParams", "Server", "__version__"]
