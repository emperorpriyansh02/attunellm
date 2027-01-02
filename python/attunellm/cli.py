"""The attunellm command: models by name, a chat, and everything the engine's
own command does."""

import os
import sys

from . import binary, hub

HELP = """\
usage: attunellm serve MODEL [options]    serve MODEL on http://127.0.0.1:8000
       attunellm run MODEL [PROMPT]       chat with MODEL here; with a PROMPT also about
                                          files: --image FILE, --sound FILE
       attunellm pull MODEL               download MODEL
       attunellm COMMAND MODEL [options]  bench, tune, calibrate, profile, embed, transcribe
       attunellm help                     every option

MODEL is a name on Hugging Face (Qwen/Qwen3-4B), a GGUF file there
(Qwen/Qwen3-4B-GGUF:Q4_K_M), or a folder or .gguf file on this computer.
The GPU is used if there is one; `--device cpu` says not to.

`serve` answers the OpenAI API (/v1/chat/completions, /v1/completions,
/v1/responses, /v1/embeddings, /v1/audio/transcriptions), Anthropic's
(/v1/messages) and Ollama's (/api/chat, /api/generate).
"""

COMMANDS = {"serve", "bench", "tune", "calibrate", "profile", "embed", "transcribe"}
# These open a model that is served by its name.
NAMED = {"serve"}


def engine_arguments(args):
    """The engine's arguments: its command, then the model's folder for its name."""
    args = list(args)
    if args and args[0] in COMMANDS and len(args) > 1 and not args[1].startswith("-"):
        name = args.pop(1)
        args[1:1] = ["--model-dir", hub.resolve(name)]
        if args[0] in NAMED and "--served-model-name" not in args:
            args += ["--served-model-name", name]
    for i, a in enumerate(args[:-1]):
        if a == "--draft-model":
            args[i + 1] = hub.resolve(args[i + 1])
    if "--model-dir" in args and "--device" not in args:
        device = "cuda" if binary.gpus() else "cpu"
        if device == "cpu":
            print("attunellm: no NVIDIA GPU found, running on the CPU, which is slow", file=sys.stderr)
        args += ["--device", device]
    return args


def main(argv=None):
    args = list(sys.argv[1:] if argv is None else argv)
    if not args or args[0] in ("-h", "--help"):
        print(HELP, end="")
        return 0
    if args[0] in ("-V", "--version", "version"):
        from . import __version__

        print(f"attunellm {__version__}")
        return 0
    try:
        if args[0] == "help":
            args = ["--help"]
        elif args[0] == "pull":
            if len(args) != 2:
                sys.exit("usage: attunellm pull MODEL")
            print(hub.resolve(args[1]))
            return 0
        elif args[0] == "run":
            from .chat import run

            return run(args[1:])
        args = engine_arguments(args)
    except hub.ModelNotFound as e:
        sys.exit(f"attunellm: {e}")
    except KeyboardInterrupt:
        return 130
    program = binary.path()
    sys.stdout.flush()
    os.execve(program, ["attunellm", *args], binary.environment())
