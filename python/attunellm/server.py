"""The engine as a server of this process: started, asked over HTTP, stopped."""

import atexit
import collections
import ctypes
import http.client
import json
import signal
import subprocess
import threading

from . import binary, hub


class EngineError(Exception):
    """The engine did not start, or refused a request."""


def _end_with_parent():
    """Linux ends the child when its parent is gone, however that ended."""
    ctypes.CDLL(None).prctl(1, signal.SIGTERM)


def arguments(model, options):
    """`serve`'s arguments: `max_context=4096` is `--max-context 4096`, True a flag alone."""
    args = ["serve", "--model-dir", hub.resolve(model), "--host", "127.0.0.1", "--port", "0", "--served-model-name", model]
    options = {k: v for k, v in options.items() if v is not None and v is not False}
    if options.get("draft_model"):
        options["draft_model"] = hub.resolve(options["draft_model"])
    options.setdefault("device", "cuda" if binary.gpus() else "cpu")
    for name, value in options.items():
        args.append("--" + name.replace("_", "-"))
        if value is not True:
            args.append(str(value))
    return args


class Server:
    """`attunellm serve MODEL` on a free port of this computer."""

    def __init__(self, model, **options):
        self.model = model
        self.url = None
        self.log = collections.deque(maxlen=200)
        self._ready = threading.Event()
        self._process = subprocess.Popen(
            [binary.path(), *arguments(model, options)],
            env=binary.environment(),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            text=True,
            errors="replace",
            preexec_fn=_end_with_parent,
        )
        atexit.register(self.close)
        threading.Thread(target=self._read, daemon=True).start()
        self._ready.wait()
        if self.url is None:
            self._process.wait()
            raise EngineError(f"the engine did not start:\n{self._last_words()}")

    def _read(self):
        for line in self._process.stderr:
            self.log.append(line.rstrip())
            if line.startswith("listening on "):
                self.url = line.split()[-1]
                self._ready.set()
        self._process.stderr.close()
        self._ready.set()

    def _last_words(self):
        return "\n".join(list(self.log)[-12:])

    def _open(self, method, path, body):
        connection = http.client.HTTPConnection(self.url.removeprefix("http://"))
        try:
            connection.request(method, path, json.dumps(body) if body is not None else None, {"Content-Type": "application/json"})
            response = connection.getresponse()
        except OSError as e:
            connection.close()
            if self._process.poll() is not None:
                raise EngineError(f"the engine stopped:\n{self._last_words()}") from e
            raise
        if response.status != 200:
            text = response.read().decode(errors="replace")
            connection.close()
            try:
                text = json.loads(text)["error"]["message"]
            except (ValueError, KeyError, TypeError):
                pass
            raise EngineError(text)
        return connection, response

    def post(self, path, body):
        """The answer to one request."""
        connection, response = self._open("POST", path, body)
        with response:
            answer = json.loads(response.read())
        connection.close()
        return answer

    def stream(self, path, body):
        """The parts of a streamed answer, as they come."""
        connection, response = self._open("POST", path, {**body, "stream": True})
        try:
            for line in response:
                if line.startswith(b"data: ") and line.strip() != b"data: [DONE]":
                    part = json.loads(line[6:])
                    if "error" in part:
                        raise EngineError(part["error"].get("message", str(part["error"])))
                    yield part
        finally:
            connection.close()

    def close(self):
        """Stops the engine and gives the GPU's memory back."""
        atexit.unregister(self.close)
        if self._process.poll() is None:
            self._process.terminate()
            try:
                self._process.wait(10)
            except subprocess.TimeoutExpired:
                self._process.kill()
                self._process.wait()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
