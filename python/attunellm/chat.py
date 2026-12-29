"""`attunellm run`: a chat with a model in the terminal."""

import sys

from .server import EngineError, Server

HELP = """\
/clear   forget the conversation
/exit    leave (or Ctrl-D)
\"\"\"      start and end a message of several lines"""


def options_of(args):
    """The model, the prompt if any, and `serve`'s options as names and values."""
    words, options = [], {}
    i = 0
    while i < len(args):
        if args[i].startswith("--"):
            name = args[i][2:].replace("-", "_")
            has_value = i + 1 < len(args) and not args[i + 1].startswith("--")
            options[name] = args[i + 1] if has_value else True
            i += 1 + has_value
        else:
            words.append(args[i])
            i += 1
    if not words:
        sys.exit("usage: attunellm run MODEL [PROMPT] [options of serve]")
    return words[0], " ".join(words[1:]), options


def answer(server, messages):
    """Prints the answer as it comes, its thoughts in grey, and returns it
    without them."""
    out, text, thinks = sys.stdout, "", False
    grey, plain = ("\033[90m", "\033[0m") if out.isatty() else ("", "")
    body = {"model": server.model, "messages": messages, "truncation": "auto", "separate_reasoning": True}
    try:
        for part in server.stream("/v1/chat/completions", body):
            for choice in part.get("choices") or []:
                delta = choice.get("delta") or {}
                for thought, piece in ((True, delta.get("reasoning_content")), (False, delta.get("content"))):
                    if not piece:
                        continue
                    if thought != thinks:
                        out.write(grey if thought else plain + "\n\n")
                        thinks = thought
                    if not thought:
                        # The template's blank lines after no thoughts at all.
                        piece = piece if text else piece.lstrip("\n")
                        text += piece
                    out.write(piece)
                    out.flush()
    finally:
        out.write(plain + "\n")
    return text


def read_message():
    line = input(">>> ")
    if not line.startswith('"""'):
        return line.strip()
    lines = [line[3:]]
    while not lines[-1].endswith('"""'):
        lines.append(input("... "))
    lines[-1] = lines[-1][:-3]
    return "\n".join(lines).strip()


def run(args):
    model, prompt, options = options_of(args)
    if not prompt and not sys.stdin.isatty():
        prompt = sys.stdin.read().strip()
    print(f"loading {model} ...", file=sys.stderr)
    try:
        with Server(model, **options) as server:
            if prompt:
                answer(server, [{"role": "user", "content": prompt}])
                return 0
            print("Ask away; /help lists the commands.", file=sys.stderr)
            return talk(server)
    except EngineError as e:
        sys.exit(f"attunellm: {e}")


def talk(server):
    try:
        import readline  # noqa: F401  (arrow keys and history in input())
    except ImportError:
        pass
    messages = []
    while True:
        try:
            said = read_message()
        except (EOFError, KeyboardInterrupt):
            print()
            return 0
        if said in ("/exit", "/bye", "/quit"):
            return 0
        if said == "/clear":
            messages.clear()
        elif said in ("/help", "/?"):
            print(HELP)
        elif said:
            messages.append({"role": "user", "content": said})
            try:
                messages.append({"role": "assistant", "content": answer(server, messages)})
            except KeyboardInterrupt:  # stops this answer alone
                messages.pop()
                print()
            except EngineError as e:
                messages.pop()
                print(f"error: {e}", file=sys.stderr)
