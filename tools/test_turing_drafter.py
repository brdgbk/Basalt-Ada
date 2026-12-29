"""turing_drafter.py: a whole run against the stand-in for `basalt serve` of test_turing_draft_vocab.py."""
import contextlib
import io
import json
import os
import socket
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))
import turing_drafter as T
from test_turing_draft_vocab import STAND_IN


@unittest.skipIf(os.name == "nt", "a POSIX script stands in for the engine")
class RunTest(unittest.TestCase):
    def setUp(self):
        self.dir = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.exe = self.dir / "basalt"
        # the stand-in is faster with the other pack, and stops at start with dmtp
        self.exe.write_text(STAND_IN.format(python=sys.executable)
                            .replace('"--draft-vocab" in args', 'args[1].endswith("other.basalt")')
                            .replace("class Handler", 'if args[-1] == "dmtp": sys.exit("no dmtp section")\n'
                                     'print("experts: 4046 in the GPU cache", flush=True)\n\nclass Handler', 1))
        self.exe.chmod(0o755)
        for n in ("m", "other"):
            (self.dir / f"{n}.basalt").write_text("")

    def run_it(self, *args, used=0):
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
        out = io.StringIO()
        with mock.patch.dict(os.environ, {"SEEN": str(self.dir / "seen"), "NEW": "2", "FASTER": "1.1"}), \
                mock.patch.object(T.P, "card_used_mib", return_value=used), contextlib.redirect_stdout(out), \
                contextlib.redirect_stderr(out):
            code = T.main([str(self.dir / "m.basalt"), *args[:1], "--basalt", str(self.exe), "--port", str(port), "--rounds", "1",
                           "--out", str(self.dir / "out"), *args[1:]])
        seen = self.dir / "seen"
        return code, out.getvalue(), [json.loads(x) for x in seen.read_text().splitlines()] if seen.exists() else []

    def test_another_pack(self):
        code, out, starts = self.run_it(str(self.dir / "other.basalt"), "--", "--draft-vocab", "short.i32")
        self.assertEqual(code, 0, out)
        self.assertEqual([Path(s[1]).name for s in starts], ["m.basalt", "other.basalt", "m.basalt"])
        for s in starts:
            self.assertEqual(s[s.index("--draft-vocab") + 1], "short.i32")
            self.assertIn("prefill_cpu_rows=144", s)
        self.assertRegex(out, r"other +109\.7 +\+9\.\d% \+/- 0\.\d .* 4,046\n")
        self.assertRegex(out, r"now-again +100\.0 +\+0\.0% \+/- 0\.0 ")
        shown = io.StringIO()
        with contextlib.redirect_stdout(shown):
            self.assertEqual(T.main(["--again", str(self.dir / "out")]), 0)
        self.assertIn(shown.getvalue().strip(), out)

    def test_a_drafter_of_the_pack_that_does_not_start(self):
        code, out, starts = self.run_it("dmtp")
        self.assertEqual(code, 1)
        self.assertEqual(starts[1][-2:], ["--drafter", "dmtp"])         # after --drafter mtp: the later one counts
        self.assertIn("no dmtp section", out)
        self.assertRegex(out, r"now-again +100\.0")
        self.assertIn("failed: dmtp", out)

    def test_refusals(self):
        self.assertEqual(self.run_it("dflash2", used=5000)[0], 2)
        for args in (("nothing.basalt",), ("dflash2", "dflash2")):
            with self.assertRaises(SystemExit):
                self.run_it(*args)


if __name__ == "__main__":
    unittest.main()
