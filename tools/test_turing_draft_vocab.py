"""turing_draft_vocab.py: the lists, the estimate, and a whole run against a stand-in for `basalt serve`."""
import contextlib
import io
import json
import os
import socket
import struct
import sys
import tempfile
import textwrap
import unittest
from collections import Counter
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))
import turing_draft_vocab as D  # noqa: E402

# a token a character. A reply is `あ` and the question's own characters, then ones no prompt holds; with --draft-vocab
# the server answers faster by the environment's FASTER.
STAND_IN = textwrap.dedent('''\
    #!{python}
    import json, os, sys
    from http.server import BaseHTTPRequestHandler, HTTPServer
    args = sys.argv[1:]
    with open(os.environ["SEEN"], "a") as f:
        f.write(json.dumps(args) + "\\n")
    ms = 10.0 / (float(os.environ["FASTER"]) if "--draft-vocab" in args else 1.0)

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *a): pass
        def reply(self, body):
            b = json.dumps(body).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(b)))
            self.end_headers()
            self.wfile.write(b)
        def do_GET(self):
            self.reply({{"loaded": True}} if self.path == "/health" else {{"data": [{{"id": "m"}}]}})
        def do_POST(self):
            r = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            if self.path == "/apply-template":
                return self.reply({{"prompt": r["messages"][0]["content"]}})
            if self.path == "/tokenize":
                return self.reply({{"tokens": [ord(c) for c in r["content"]]}})
            n = r["max_tokens"]
            text = ("あ" * n)[:n - int(os.environ["NEW"])] + "".join(chr(0x4e00 + (r["seed"] + i) % 500) for i in range(int(os.environ["NEW"])))
            jitter = 1 + 0.001 * (r["seed"] % 7) * ("--draft-vocab" in args)
            self.reply({{"choices": [{{"message": {{"content": text}}}}],
                         "timings": {{"predicted_n": n, "predicted_ms": ms * n * jitter, "draft_n": n, "draft_n_accepted": n // 2,
                                      "decode_windows": n // 2}}}})

    HTTPServer(("127.0.0.1", int(args[args.index("--port") + 1])), Handler).serve_forever()
    ''')
PACK = [*range(0, 128), 200000]
SHIP = [*range(0, 100), 200000]


class ListTest(unittest.TestCase):
    used = Counter({5: 9, 300: 7, 250: 4, 400: 1})

    def test_new_lists_in_file_order(self):
        self.assertEqual(D.make_list("add", PACK, SHIP, self.used), [*range(128), 250, 300, 400, 200000])
        self.assertEqual(D.make_list("tier", PACK, SHIP, self.used), [*PACK, 250, 300, 400])
        self.assertEqual(D.make_list("add1", PACK, SHIP, self.used), [*range(128), 300, 200000])
        self.assertEqual(D.make_list("tier2", PACK, SHIP, self.used), [*PACK, 250, 300])
        self.assertEqual(D.make_list("ship", PACK, SHIP, self.used), SHIP)
        self.assertEqual(D.make_list("short", PACK, SHIP, Counter([110, 300, 5])), [*range(100), 110, 300, 200000])
        self.assertEqual(D.make_list("add", PACK, SHIP, Counter()), PACK)

    def test_a_pack_list_that_has_an_added_tier_keeps_it(self):
        self.assertEqual(D.tiers([1, 5, 9, 2, 6]), ([1, 5, 9], [2, 6]))
        self.assertEqual(D.make_list("tier", [1, 5, 9, 2, 6], SHIP, Counter([4])), [1, 5, 9, 2, 4, 6])
        self.assertEqual(D.make_list("add", [1, 5, 9, 2, 6], SHIP, Counter([4])), [1, 4, 5, 9, 2, 6])

    def test_tiers_that_cannot_be_told_apart_are_refused(self):
        with self.assertRaises(RuntimeError):
            D.make_list("tier", [1, 2], SHIP, Counter([7]))

    def test_the_list_is_read_from_the_pack(self):
        from model_file import ModelWriter
        with tempfile.TemporaryDirectory() as d:
            w = ModelWriter(str(Path(d) / "m.basalt"))
            w.add_bytes("mtp/draft_vocab", struct.pack("<3i", 4, 9, 2))
            w.close()
            self.assertEqual(D.pack_list(Path(d) / "m.basalt"), [4, 9, 2])

    def test_follow_counts_what_neither_list_nor_conversation_holds(self):
        self.assertEqual(D.follow([50], [1, 60, 60, 50, 61], [1], 1.0), (2, 0))
        full = list(range(1000, 1000 + D.PROMPT_ROWS + 5))      # the prompt's latest tokens keep the rows
        self.assertEqual(D.follow(full, [1000, full[-1]], [], 1.0), (1, 0))

    def test_follow_reads_the_added_tier_for_a_while(self):
        ids, idle = [5, 9, 2, 3], [5] * D.TIER_WINDOWS
        self.assertEqual(D.follow([], [5, 2, 3], ids, 1.0), (1, 1))     # the first one opens the tier
        self.assertEqual(D.follow([], [2, *idle, 3], ids, 1.0), (2, D.TIER_WINDOWS))
        self.assertEqual(D.follow([], [2, *idle, 3], ids, 2.0), (1, D.TIER_WINDOWS + 1))
        self.assertEqual(D.rows_read(ids, 0.5), 2 + D.CONTEXT_ROWS + 1)

    def test_the_shipped_list_has_one_tier(self):
        base, added = D.tiers(D.shipped_list())
        self.assertEqual((len(base), added), (24000, []))

    def test_most_gain(self):
        t = [{"draft_n_accepted": 80, "decode_windows": 100}]
        self.assertEqual(D.most_gain(0.0, t), 0.0)
        self.assertAlmostEqual(D.most_gain(0.05, t), 1 / (1 - 0.05 * 0.8 / 0.95) - 1)

    def test_change_is_paired(self):
        def rows(*ms):
            return [{"timings": {"predicted_n": 100, "predicted_ms": x}} for x in ms]
        mean, err = D.change(rows(500, 1000), [rows(550, 1100), rows(550, 1100)])
        self.assertAlmostEqual(mean, 9.53, 2)
        self.assertAlmostEqual(err, 0.0, 6)

    def test_the_questions_are_apart(self):
        asked = D.requests()
        self.assertEqual(len(set(asked)), 180)
        for held in D.GROUPS["Japanese"] + D.GROUPS["code"] + D.GROUPS["tool calls"]:
            self.assertNotIn(held[0], asked)
            self.assertFalse([t for t in D.TOPICS if t in held[0]], held[0])


@unittest.skipIf(os.name == "nt", "a POSIX script stands in for the engine")
class RunTest(unittest.TestCase):
    def run_it(self, *args, new=100, faster="1.1", pack=()):
        self.dir = Path(self.enterContext(tempfile.TemporaryDirectory()))
        exe, model = self.dir / "basalt", self.dir / "m.basalt"
        exe.write_text(STAND_IN.format(python=sys.executable))
        exe.chmod(0o755)
        model.write_text("")
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
        out = io.StringIO()
        with mock.patch.dict(os.environ, {"SEEN": str(self.dir / "seen"), "NEW": str(new), "FASTER": faster}), \
                mock.patch.object(D, "pack_list", return_value=[*PACK[:-1], ord("あ"), 200000, *pack]), \
                mock.patch.object(D, "shipped_list", return_value=[*SHIP[:-1], ord("あ"), 200000]), \
                mock.patch.object(D.P, "card_used_mib", return_value=0), contextlib.redirect_stdout(out):
            code = D.main([str(model), "--basalt", str(exe), "--port", str(port), "--out", str(self.dir / "out"), *args])
        self.starts = [json.loads(x) for x in (self.dir / "seen").read_text().splitlines()]
        return code, out.getvalue()

    def test_a_whole_run(self):
        code, out = self.run_it("--lists", "short,ship,add,tier")
        self.assertEqual(code, 0, out)
        given = [Path(s[s.index("--draft-vocab") + 1]).name if "--draft-vocab" in s else None for s in self.starts]
        self.assertEqual(given, [None, None, "short.i32", "ship.i32", "add.i32", "tier.i32", None])
        for s in self.starts:
            self.assertIn("prefill_cpu_rows=144", s)
        raw = (self.dir / "out" / "add.i32").read_bytes()
        ids = struct.unpack(f"<{len(raw) // 4}i", raw)
        self.assertEqual(list(ids), sorted(set(ids)))
        self.assertIn(0x4e00, ids)
        self.assertRegex(out, r"lacked 25\.0% of the tokens of 36 Japanese replies")
        self.assertRegex(out, r"the best list is (short|ship|add|tier) \(\+9\.\d% in Japanese\)")
        self.assertRegex(out, r"pack-again +100\.0 +\+0\.0% \+/- 0\.0 ")
        shown = io.StringIO()
        with contextlib.redirect_stdout(shown):
            self.assertEqual(D.main(["--again", str(self.dir / "out")]), 0)
        self.assertIn("the best list is", shown.getvalue())

    def test_no_better_list(self):
        _, out = self.run_it("--rounds", "1", faster="1.0")
        self.assertIn("keep the pack's", out)

    def test_it_ends_when_the_list_has_no_gap(self):
        code, out = self.run_it(new=2)
        self.assertEqual(code, 0)
        self.assertEqual(len(self.starts), 1)
        self.assertIn("no list was made", out)

    def test_a_long_list_is_reason_enough(self):
        code, out = self.run_it("--rounds", "1", new=2, pack=range(1, 400, 2))
        self.assertEqual(code, 0, out)
        self.assertEqual(len(self.starts), 5)
        self.assertRegex(out, r"pack-again .* 642\n")


if __name__ == "__main__":
    unittest.main()
