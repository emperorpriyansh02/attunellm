"""The Python side of AttuneLLM, against a stand-in for the engine.

    python -m unittest discover -s python/tests
"""

import contextlib
import io
import json
import os
import stat
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from attunellm import LLM, EngineError, SamplingParams, Server, chat, cli, hub  # noqa: E402

# Answers as the engine does, and repeats what it was asked.
STAND_IN = '''#!%s
import http.server, json, sys
if "broken" in sys.argv: sys.exit("no such model")
class H(http.server.BaseHTTPRequestHandler):
    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        code, chat = 200, "messages" in body
        if body.get("temperature") == -1: code, answer = 400, {"error": {"message": "temperature -1"}}
        elif self.path == "/v1/embeddings": answer = {"data": [{"index": i, "embedding": [len(t)]} for i, t in reversed(list(enumerate(body["input"])))]}
        else:
            text = body["messages"][-1]["content"] if chat else str(body["prompt"])
            text = json.dumps({"echo": text, "max_tokens": body.get("max_tokens"), "model": body["model"], "turns": len(body.get("messages", []))})
            piece = {"index": 0, "finish_reason": "stop"}
            answer = {"choices": [{**piece, "message": {"content": text}} if chat else {**piece, "text": text}], "usage": {"prompt_tokens": 3, "completion_tokens": 5}}
        self.send_response(code); self.end_headers()
        if body.get("stream"):
            for c in text: self.wfile.write(b"data: " + json.dumps({"choices": [{"delta": {"content": c}}]}).encode() + b"\\n\\n")
            self.wfile.write(b"data: [DONE]\\n\\n")
        else: self.wfile.write(json.dumps(answer).encode())
    def log_message(self, *a): pass
http.server.ThreadingHTTPServer.request_queue_size = 256  # as many as LLM() asks at once
s = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H)
print("engine:", *sys.argv[1:], file=sys.stderr); print(f"listening on http://127.0.0.1:{s.server_port}", file=sys.stderr, flush=True)
s.serve_forever()
''' % sys.executable


class Package(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        self.model = str(self.folder / "model")
        os.mkdir(self.model)
        engine = self.folder / "engine"
        engine.write_text(STAND_IN)
        engine.chmod(engine.stat().st_mode | stat.S_IXUSR)
        for patch in (mock.patch.dict(os.environ, ATTUNELLM_BINARY=str(engine)), mock.patch("attunellm.binary.gpus", lambda: 0)):
            patch.start()
            self.addCleanup(patch.stop)

    def test_answers_come_in_the_prompts_order(self):
        with LLM(self.model) as llm:
            prompts = [f"prompt {i}" for i in range(40)]
            params = [SamplingParams(max_tokens=i) for i in range(40)]
            got = llm.generate(prompts, params)
            said = [json.loads(o.outputs[0].text) for o in got]
            self.assertEqual([s["echo"] for s in said], prompts)
            self.assertEqual([s["max_tokens"] for s in said], list(range(40)))
            self.assertEqual((got[0].prompt_tokens, got[0].completion_tokens), (3, 5))
            self.assertEqual(json.loads(llm.generate([1, 2, 3])[0].outputs[0].text)["echo"], "[1, 2, 3]")
            self.assertEqual(llm.generate([]), [])
            self.assertEqual(llm.embed(["a", "abc"]), [[1], [3]])
            one = llm.chat([{"role": "user", "content": "hi"}])
            two = llm.chat([[{"role": "user", "content": "a"}], [{"role": "user", "content": "b"}]])
            self.assertEqual((len(one), len(two)), (1, 2))
            with self.assertRaisesRegex(EngineError, "temperature -1"):
                llm.generate("x", SamplingParams(temperature=-1))
            with self.assertRaises(ValueError):
                llm.generate(["a", "b"], [SamplingParams()])

    def test_the_engine_gets_the_options_and_stops(self):
        s = Server(self.model, max_context=4096, no_prefix_cache=True, kv_pages=None)
        line = next(x for x in s.log if x.startswith("engine:"))
        self.assertIn(f"serve --model-dir {self.model} ", line)
        self.assertIn("--max-context 4096 --no-prefix-cache --device cpu", line)
        self.assertNotIn("kv-pages", line)
        s.close()
        self.assertIsNotNone(s._process.poll())
        with self.assertRaisesRegex(EngineError, "no such model"):
            Server(self.model, draft_match="broken")

    def test_a_chat_keeps_its_turns(self):
        out, lines = io.StringIO(), iter(["hello", '"""two', 'lines"""', "/clear", "again", "/exit"])
        with Server(self.model) as s, mock.patch("builtins.input", lambda _: next(lines)), contextlib.redirect_stdout(out):
            self.assertEqual(chat.talk(s), 0)
        said = [json.loads(x) for x in out.getvalue().splitlines()]
        self.assertEqual([(x["echo"], x["turns"]) for x in said], [("hello", 1), ("two\nlines", 3), ("again", 1)])
        got = chat.options_of(["m", "why", "so?", "--max-context", "99", "--no-prefix-cache"])
        self.assertEqual(got, ("m", "why so?", {"max_context": "99", "no_prefix_cache": True}))

    def test_a_question_about_files(self):
        with tempfile.TemporaryDirectory() as d:
            photo, talk = Path(d, "a.jpg"), Path(d, "b.wav")
            photo.write_bytes(b"Man")
            talk.write_bytes(b"Man")
            parts, rest = chat.files_of(["m", "what?", "--image", str(photo), "--sound", str(talk), "--max-batch", "1"])
        self.assertEqual(rest, ["m", "what?", "--max-batch", "1"])
        self.assertEqual(parts[0], {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,TWFu"}})
        self.assertEqual(parts[1], {"type": "input_audio", "input_audio": {"data": "TWFu", "format": "wav"}})
        for bad in (["m", "what?", "--image"], ["m", "what?", "--image", "/no/such/file"], ["m", "--image", __file__]):
            with self.subTest(bad), mock.patch("sys.stdin") as stdin, self.assertRaises(SystemExit) as stop:
                stdin.isatty.return_value = True
                chat.run(bad)
            self.assertIn("attunellm: ", str(stop.exception.code))

    def test_a_name_becomes_a_folder(self):
        with mock.patch("attunellm.hub.resolve", lambda n: f"/models/{n}"), contextlib.redirect_stderr(io.StringIO()):
            got = cli.engine_arguments(["serve", "a/b", "--port", "1", "--draft-model", "c/d"])
            self.assertEqual(
                got,
                "serve --model-dir /models/a/b --port 1 --draft-model /models/c/d --served-model-name a/b --device cpu".split(),
            )
            got = cli.engine_arguments(["bench", "a/b", "--prompt", "hi", "--device", "cuda"])
            self.assertEqual(got, "bench --model-dir /models/a/b --prompt hi --device cuda".split())
        # The engine's own way stays as it is.
        self.assertEqual(cli.engine_arguments(["serve", "--model-dir", "m", "--device", "cpu"])[1:3], ["--model-dir", "m"])
        self.assertEqual(cli.engine_arguments(["--help"]), ["--help"])

    def test_models_by_name(self):
        self.assertEqual(hub.resolve(self.model), self.model)
        for bad in ("no-such-model", "a/b/c", "../x y"):
            with self.assertRaises(hub.ModelNotFound):
                hub.resolve(bad)
        files = ["m-IQ4_K_M.gguf", "m-Q4_K_M_L.gguf", "m-Q4_K_M.gguf", "m-Q8_0.gguf", "m-F16-00001-of-00002.gguf"]
        self.assertEqual(hub.pick_gguf("r", files, ""), "m-Q4_K_M.gguf")
        self.assertEqual(hub.pick_gguf("r", files, "q8_0"), "m-Q8_0.gguf")
        self.assertEqual(hub.pick_gguf("r", ["only.gguf"], ""), "only.gguf")
        towers = ["mmproj-BF16.gguf", "mmproj-F16.gguf", "mmproj-F32.gguf"]
        self.assertEqual(hub.pick_mmproj([*files, *towers]), "mmproj-F16.gguf")
        self.assertEqual(hub.pick_mmproj(["m-mmproj-f32.gguf", "m-Q8_0.gguf"]), "m-mmproj-f32.gguf")
        self.assertIsNone(hub.pick_mmproj(["m-Q4_K_M.gguf"]))
        with self.assertRaisesRegex(hub.ModelNotFound, "Q8_0"):
            hub.pick_gguf("r", files, "Q2_K")
        # As ggml-org's and unsloth's repositories of Qwen3.6 27B are.
        files = [f"Qwen3.6-27B-{q}.gguf" for q in ("Q4_K_M", "UD-Q4_K_XL", "Q8_0", "IQ4_XS")]
        files += ["mtp-Qwen3.6-27B-Q4_0.gguf", "dflash-Qwen3.6-27B-Q8_0.gguf", "mmproj-F16.gguf", "a-imatrix.gguf"]
        self.assertEqual(hub.pick_gguf("r", files, "UD-Q4_K_XL"), "Qwen3.6-27B-UD-Q4_K_XL.gguf")
        self.assertEqual(hub.pick_gguf("r", files, "Q8_0"), "Qwen3.6-27B-Q8_0.gguf")
        with self.assertRaises(hub.ModelNotFound):  # a drafter's alone
            hub.pick_gguf("r", files, "Q4_0")
        # And of Qwen4 35B: a folder for each, whose models are in two files.
        name = "Qwen4-35B-A3B"
        files = [f"{q}/{name}-{q}-0000{i}-of-00002.gguf" for q in ("Q8_0", "UD-IQ4_XS", "UD-Q4_K_M") for i in (1, 2)]
        files += [f"MTP/mtp-{name}-Q4_K.gguf", "mmproj-F16.gguf"]
        first = f"UD-Q4_K_M/{name}-UD-Q4_K_M-00001-of-00002.gguf"
        self.assertEqual(hub.pick_gguf("r", files, ""), first)
        self.assertEqual(hub.gguf_parts(first), [first, first.replace("00001", "00002")])
        self.assertEqual(hub.gguf_parts("m-Q8_0.gguf"), ["m-Q8_0.gguf"])

    def test_a_download_in_mistral_s_format_is_whole_with_every_file(self):
        folder = tempfile.mkdtemp()
        for name in ("params.json", "tekken.json"):
            open(os.path.join(folder, name), "w").close()
        self.assertFalse(hub._whole_mistral(folder))
        with open(os.path.join(folder, "consolidated.safetensors.index.json"), "w") as f:
            json.dump({"weight_map": {"a": "consolidated-1.safetensors"}}, f)
        self.assertFalse(hub._whole_mistral(folder))
        open(os.path.join(folder, "consolidated-1.safetensors"), "w").close()
        self.assertTrue(hub._whole_mistral(folder))

    def test_a_half_download_is_not_whole(self):
        folder = Path(self.model)
        self.assertFalse(hub._whole(folder))
        for name in ("config.json", "tokenizer.json", "a.safetensors"):
            (folder / name).write_text("{}")
        self.assertTrue(hub._whole(folder))
        (folder / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {"x": "a.safetensors", "y": "b.safetensors"}}))
        self.assertFalse(hub._whole(folder))
        (folder / "b.safetensors").write_text("")
        self.assertTrue(hub._whole(folder))


if __name__ == "__main__":
    unittest.main()
