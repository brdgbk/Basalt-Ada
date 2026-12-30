"""turing_behavior.py: whole runs against the repository's own server with a stand-in for the engine."""
import contextlib
import io
import json
import re
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[1])]
import turing_behavior as T
from serve.engine.mock import MockEngine
from serve.handler import serve
from serve.models.qwen4 import MARK, Qwen4, Qwen4Template
from serve.service import Service
from serve.util.text import ByteTokenizer

# what a good model writes where a case only tests the argument
WRITTEN = {"delete with an empty text": [("patch", {"path": "config.py", "old_string": "DEBUG = True\n", "new_string": ""})],
           "code": [("write_file", {"path": "hello.py", "content": 'def greet(name):\n    return f"こんにちは、{name}さん"\n\nprint(greet("世界"))'})],
           "two calls": [("get_weather", {"city": "東京"}), ("get_weather", {"city": "大阪"})]}


def written(calls: list) -> str:
    def value(v) -> str:
        return v if isinstance(v, str) else json.dumps(v, ensure_ascii=False)
    # an empty text is closed after one newline, as Qwen4 also writes it
    return "\n".join(f"<tool_call>\n<function={n}>\n" + "".join(
        f"<parameter={k}>\n{value(v) + chr(10) if v != '' else ''}</parameter>\n" for k, v in a.items()) + "</function>\n</tool_call>"
        for n, a in calls)


class Model(MockEngine):
    """Answers each request of the tool from its prompt's text. `forgets`: the fact it gets wrong; `cuts`: ends a patch early."""

    def __init__(self, tok, forgets=None, cuts=False):
        super().__init__(tok, "", max_context=200000)
        self.forgets, self.cuts = forgets, cuts

    def answer(self, prompt: str) -> str:
        said = re.split(r"<\|im_start\|>", prompt)
        asked = next(x for x in reversed(said) if x.startswith("user\n"))[5:].split("<|im_end|>")[0].strip()
        if asked.startswith("これまでの記録から"):
            return "\n".join(f"{n}. {self.recall(prompt, key)}" for n, key in re.findall(r"^(\d)\. (.+)$", asked, re.M))
        if m := re.match(r"(.+)を memory_save で", asked):
            return written([("memory_save", {"key": m[1], "value": self.recall(prompt, m[1])})])
        name, _, wanted = next((c for c in T.CASES if c[1] == asked), ("", "", []))
        if wanted is None:
            turns = prompt[prompt.rindex(asked):].count("<tool_call>")
            return [written([("read_file", {"path": "app/config.json"})]),
                    written([("patch", {"path": "app/config.json", "old_string": "8080", "new_string": "9090"})]),
                    written([("read_file", {"path": "app/config.json"})]), "9090 に変えました。"][turns]
        text = written(WRITTEN.get(name, wanted)) or "お疲れさまでした。"
        return text[:text.index("<parameter=new_string>")] if self.cuts and "=patch>" in text else text

    def recall(self, prompt: str, key: str) -> str:
        return "9999" if key == self.forgets else re.search(re.escape(key) + "は「(.+?)」です。", prompt)[1]

    def _run(self, ids, max_new, sampling, cancel, embeddings=None):
        prompt = self.tok.decode(ids.ids() if hasattr(ids, "ids") else ids)
        text = self.answer(prompt)
        if prompt.endswith("<think>"):
            text = "考えています。</think>" + text
        self.script = self.tok.encode(text + "<|im_end|>", parse_special=True)
        yield from super()._run(ids, max_new, sampling, cancel, embeddings)


class RunTest(unittest.TestCase):
    def run_it(self, *args, used=0, **model):
        d = Path(self.enterContext(tempfile.TemporaryDirectory()))
        for n in ("m.basalt", "basalt", "older"):
            (d / n).write_text("")
        starts = []

        class Server(T.P.Server):
            def __init__(self, command, port, log, start_s):
                starts.append(command)
                tok = ByteTokenizer()
                tok.SPECIALS = [*tok.SPECIALS, *MARK]
                svc = Service(Model(tok, **model), tok, Qwen4Template(), model_name="qwen4", dialect=Qwen4())
                self.httpd = serve(svc, port=0)
                self.url, self.model = f"http://127.0.0.1:{self.httpd.server_address[1]}", "qwen4"

            def stop(self):
                self.httpd.shutdown()
                self.httpd.server_close()

            def keep_engine_log(self, to):
                pass

        out = io.StringIO()
        with mock.patch.object(T.P, "Server", Server), mock.patch.object(T.P, "card_used_mib", return_value=used), \
                mock.patch.object(T.P.Server, "chat", return_value={}), contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
            code = T.main([str(d / "m.basalt"), "--basalt", str(d / "basalt"), "--out", str(d / "out"),
                           *(str(d / x) if x == "older" else x for x in args)])
        return code, out.getvalue(), starts

    def test_a_good_model_passes_everything(self):
        code, out, starts = self.run_it("--lengths", "16000", "--before", "older", "--", "--draft-vocab", "short.i32")
        self.assertEqual(code, 0, out)
        self.assertEqual([Path(s[0]).name for s in starts], ["basalt", "older"])
        for s in starts:
            self.assertIn("prefill_cpu_rows=144", s)
            self.assertEqual(s[s.index("--draft-vocab") + 1], "short.i32")
        table = out[out.index("=== summary"):]
        self.assertRegex(table, r"1[56],\d{3} tokens: 8 of 8 facts, tool call ok")
        for name, *_ in T.CASES:
            self.assertRegex(table, rf"\n  {re.escape(name)} +3 +3\n")
        self.assertNotIn("broken", table)
        self.assertNotIn("other:", table)

    def test_what_goes_wrong_is_named(self):
        key, value = T.long_chat(16000, lambda m: sum(len(x["content"].encode()) for x in m))[1][0]
        code, out, _ = self.run_it("--lengths", "16000", forgets=key, cuts=True)
        self.assertEqual(code, 0, out)
        table = out[out.index("=== summary"):]
        self.assertIn("7 of 8 facts, tool call NOT as asked", table)
        self.assertIn(f"{key} (6% in): wanted {value}, got '9999'", table)
        self.assertRegex(table, r"delete with an empty text +0 \(3 broken\)")
        self.assertRegex(table, r"now, delete with an empty text, whole: broken: ")

    def test_refusals(self):
        self.assertEqual(self.run_it("--lengths", "none", used=5000)[0], 2)
        for args in (("--lengths", "100"), ("--lengths", "x"), ("--before", "nothing")):
            with self.assertRaises(SystemExit):
                self.run_it(*args)


class CheckTest(unittest.TestCase):
    def test_a_chat_keeps_its_length_and_spreads_its_facts(self):
        def count(m):
            return sum(len(x["content"]) for x in m)
        for length in (8000, 40000):
            chat, facts = T.long_chat(length, count)
            text = "\n".join(x["content"] for x in chat)
            self.assertLessEqual(count(chat), length)
            self.assertGreater(count(chat), 0.95 * length)
            at = [text.index(f"{k}は「{v}」です。") / len(text) for k, v in facts]
            for i, x in enumerate(at):
                self.assertAlmostEqual(x, (i + 0.5) / T.FACTS, delta=0.08)
            self.assertEqual(len({v for _, v in facts}), T.FACTS)

    def test_calls_a_client_cannot_use(self):
        def reply(name="set_label", args='{"message_id":1,"label":""}', finish="tool_calls", text=""):
            return {"text": text, "thinking": "", "calls": [("a", name, args)] if name else [], "finish": finish}
        self.assertEqual(T.sound_calls(reply(), T.TOOLS), [("set_label", {"message_id": 1, "label": ""})])
        for r in (reply(args='{"message_id":1'), reply(args='{"message_id":"1","label":""}'), reply(args='{"message_id":1,"label":"x"}'),
                  reply(args='{"label":""}'), reply(name="nothing"), reply(finish="length"), reply(finish="stop"),
                  reply(name=None, finish="stop", text="<function=set_label>"),
                  reply("set_version", '{"package":"core","version":1.1}'),
                  reply("todo_list", '{"todos":[{"id":"1","content":"x"}]}')):
            with self.assertRaises(T.Broken):
                T.sound_calls(r, T.TOOLS)


if __name__ == "__main__":
    unittest.main()
