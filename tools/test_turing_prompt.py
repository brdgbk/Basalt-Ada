"""turing_prompt.py: a whole run against a stand-in for `basalt serve`, and the table's arithmetic."""
import contextlib
import io
import json
import os
import socket
import sys
import tempfile
import textwrap
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))
import turing_prompt as P  # noqa: E402

# a token a character; a prompt costs 2 ms a token, half of it with --exp. `BROKEN` in the
# environment names a flag it exits on.
STAND_IN = textwrap.dedent('''\
    #!{python}
    import json, os, sys, time
    from http.server import BaseHTTPRequestHandler, HTTPServer
    args = sys.argv[1:]
    with open(os.environ["SEEN"], "a") as f:
        f.write(json.dumps(args) + "\\n")
    if os.environ.get("BROKEN") in args:
        sys.exit("unknown flag")
    with open(os.environ["ENGINE_LOG"], "a") as f:      # one file for every start, as the server's
        f.write("".join(time.strftime("%m-%d %H:%M:%S ") + x + "\\n" for x in os.environ["LINES"].splitlines()))
    print("[server] engine log: " + os.environ["ENGINE_LOG"], flush=True)
    per = 1.0 if "--exp" in args else 2.0
    asked = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *a): pass
        def reply(self, body):
            b = json.dumps(body).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(b)))
            self.end_headers()
            self.wfile.write(b)
        def do_GET(self):
            asked.append(self.path)
            ready = asked.count("/health") > 1
            self.reply({{"loaded": ready, "loading": not ready}} if self.path == "/health" else {{"data": [{{"id": "m"}}]}})
        def do_POST(self):
            r = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            if self.path == "/apply-template":
                return self.reply({{"prompt": "<user>" + r["messages"][0]["content"]}})
            if self.path == "/tokenize":
                return self.reply({{"tokens": list(range(len(r["content"])))}})
            n = len("<user>" + r["messages"][0]["content"])
            self.reply({{"timings": {{"cache_n": 0, "prompt_n": n, "prompt_ms": per * n, "predicted_n": r["max_tokens"],
                                    "predicted_ms": 10.0 * r["max_tokens"], "draft_n": 40, "draft_n_accepted": 20,
                                    "decode_windows": 20}}}})

    HTTPServer(("127.0.0.1", int(args[args.index("--port") + 1])), Handler).serve_forever()
    ''')


PARTS = ("I basalt serve: prompt read parts: {} tokens, 1 chunks; lend {} ms, run 500.0 ms (routing waits 300.0, CPU waits 100.0, "
         "end waits 40.0, draft layer 30.0, n-gram 20.0, other 10.0); experts: 5000 resident, 900 copied (200 ahead, 150 of "
         "them used), 700 on the CPU with 4000 rows\n")
ENGINE_LOG = "an engine line\n" + PARTS.format(296, 60.0) + PARTS.format(298, 80.0) + PARTS.format(120, 9.0)


@unittest.skipIf(os.name == "nt", "a POSIX script stands in for the engine")
class RunTest(unittest.TestCase):
    def run_it(self, *args, used=0, **env):
        self.dir = Path(self.enterContext(tempfile.TemporaryDirectory()))
        exe, model, log = self.dir / "basalt", self.dir / "m.basalt", self.dir / "engine.log"
        exe.write_text(STAND_IN.format(python=sys.executable))
        exe.chmod(0o755)
        model.write_text("")
        log.write_text("01-01 00:00:00 " + PARTS.format(299, 9999.0))
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
        env = {"SEEN": str(self.dir / "seen"), "ENGINE_LOG": str(log), "LINES": ENGINE_LOG, **env}
        out, err = io.StringIO(), io.StringIO()
        with mock.patch.dict(os.environ, env), mock.patch.object(P, "card_used_mib", return_value=used), \
                contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = P.main([str(model), "--basalt", str(exe), "--port", str(port), "--out", str(self.dir / "out"),
                           "--rounds", "2", "--lengths", "40,300", *args])
        seen = self.dir / "seen"
        self.starts = [json.loads(x) for x in seen.read_text().splitlines()] if seen.exists() else []
        return code, out.getvalue(), err.getvalue()

    def test_every_setting_in_order(self):
        code, out, _ = self.run_it("--only", "share1,cpu48,everyday+ahead+q8+workers11,share1-again", "--", "--threads-note", "x")
        self.assertEqual(code, 0, out)
        self.assertEqual([[s[i + 1] for i, x in enumerate(s) if x in ("--exp", "--pool-workers")] for s in self.starts],
                         [[], ["prefill_cpu_rows=48"], ["prefill_cpu_rows=144", "read_ahead=1", "hc_q8=1", "11"], []])
        for s in self.starts:
            self.assertEqual(s[0], "serve")
            self.assertIn("--threads-note", s)
            self.assertNotIn("--short-read", s)
            self.assertEqual(s[s.index("--host") + 1], "127.0.0.1")
        r = json.loads((self.dir / "out" / "results.json").read_text())
        # the prompts fill their length exactly, and every setting reads the same ones
        self.assertEqual([t["prompt_n"] for t in r["share1"]["reads"]["300"]], [300, 300])
        self.assertRegex(out, r"cpu48 +40 \(-50%\) +300 \(-50%\)")
        self.assertRegex(out, r"drift +\+0% +\+0%")
        self.assertRegex(out, r"share1-again +100\.0 +200\.00 +50\.0% +2\.00")
        self.assertRegex(out, r"cpu48 +100\.0 \(\+0\.0%\) +200\.00 \(\+0\.0%\)")
        self.assertEqual([len(r["cpu48"]["replies"][x]) for x in ("Japanese", "English")], [12, 6])
        self.assertEqual((self.dir / "out" / "engine-cpu48.log").read_text().count("an engine line"), 1)
        # the engine's lines of about 300 tokens, not the one of 120; 20 or 30 of the 600 ms are outside its lending and run
        self.assertRegex(out, r"share1 300 +70 +300 +100 +40 +30 +20 +10 +30 +5000 +900 +200 +150 +700 +4000\n")
        self.assertNotIn("share1 40 ", out)

    def test_before_is_another_engine(self):
        with tempfile.TemporaryDirectory() as d:
            old = Path(d) / "basalt-before"
            old.write_text(STAND_IN.format(python=sys.executable).replace("args = sys.argv[1:]", 'args = ["old", *sys.argv[1:]]'))
            old.chmod(0o755)
            code, out, _ = self.run_it("--before", str(old))
        self.assertEqual(code, 0, out)
        self.assertEqual([s[0] for s in self.starts], ["old", *["serve"] * 5, "old"])
        self.assertEqual(self.starts[0][1:], self.starts[1])
        self.assertRegex(out, r"\ndrift +\+0\.0% +\+0\.0%")

    def test_before_needs_its_engine(self):
        with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()) as err:
            P.parse(["m", "--only", "everyday,before"])
        self.assertIn("--before", err.getvalue())

    def test_again_counts_each_start_alone(self):
        run = Path(self.enterContext(tempfile.TemporaryDirectory()))
        reads = {"300": [{"prompt_n": 300, "prompt_ms": 700.0}]}
        reply = {"tok_s": 1.0, "kept": 0.5, "drafts": 1.0}
        (run / "results.json").write_text(json.dumps({n: {"reads": reads, "reply": reply} for n in ("everyday", "cpu24")}))
        first = PARTS.format(300, 10.0) * 3
        (run / "engine-everyday.log").write_text(first)
        (run / "engine-cpu24.log").write_text(first + PARTS.format(300, 50.0) * 3)
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            self.assertEqual(P.main(["--again", str(run)]), 0)
        self.assertRegex(out.getvalue(), r"everyday 300 +10 +300")
        self.assertRegex(out.getvalue(), r"cpu24 300 +50 +300")

    def test_names(self):
        self.assertEqual(P.setting("cpu144-read64-again"),
                         ["--prefill-cpu-share", "1", "--short-read", "64", "--exp", "prefill_cpu_rows=144"])
        self.assertEqual(P.setting("everyday-again"), P.setting("before"))
        self.assertEqual(P.setting("everyday+q8")[-2:], ["--exp", "hc_q8=1"])
        self.assertIsNone(P.setting("everyday+q9"))
        self.assertIsNone(P.setting("cpu"))

    def test_a_setting_that_does_not_start_leaves_the_others(self):
        code, out, _ = self.run_it("--only", "original,original+workers11,cpu144", BROKEN="--pool-workers")
        self.assertEqual(code, 1)
        self.assertIn("exit code 1", out)
        self.assertIn("failed: original+workers11", out)
        self.assertEqual(sorted(json.loads((self.dir / "out" / "results.json").read_text())), ["cpu144", "original"])

    def test_a_card_in_use_is_refused(self):
        code, _, err = self.run_it(used=9000)
        self.assertEqual(code, 2)
        self.assertIn("9000 MiB in use", err)
        self.assertEqual(self.starts, [])


class PromptTest(unittest.TestCase):
    def test_lengths_and_starts(self):
        texts = {(n, r): P.prompt_text(n, r, len) for n in P.LENGTHS for r in range(3)}
        for (n, _), t in texts.items():
            self.assertEqual(len(t), n)
            self.assertTrue(t.endswith(P.ENDING))
        self.assertEqual(len({t[:t.index('。')] for t in texts.values()}), len(texts))
        self.assertEqual(texts[100, 0], P.prompt_text(100, 0, len))


if __name__ == "__main__":
    unittest.main()
