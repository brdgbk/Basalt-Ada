"""japanese_check.py: what counts as not Japanese, and a run against a stand-in server."""
import contextlib
import io
import json
import sys
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import japanese_check as J  # noqa: E402


class FoundTest(unittest.TestCase):
    def kinds(self, reply, question=""):
        return [k for k, v in J.found(question, reply).items() if v]

    def test_japanese_is_clean(self):
        for q in J.QUESTIONS:
            self.assertEqual(self.kinds(q), [], q)
        self.assertEqual(self.kinds("机の上の国語辞典と体育館、会社の図書、髙橋さんと﨑山さん。頬、剝、塡、𠮟る。"), [])
        self.assertEqual(self.kinds("Wi-FiやiPhone、YouTube、PCのCPU、5 kgは数えません。`pip install`も https://example.com/abc も。"), [])
        self.assertEqual(self.kinds("```sh\nls 这\n```\n以上です。"), [])

    def test_what_counts(self):
        self.assertEqual(self.kinds("这は問題ありません"), ["simplified"])
        self.assertEqual(self.kinds("時间を決める"), ["simplified"])
        self.assertEqual(self.kinds("とても 좋은 方法です"), ["hangul"])
        self.assertEqual(self.kinds("これはactually大切です"), ["english"])
        self.assertEqual(self.kinds("pythonで書きます", "pythonの書き方は？"), [])


class ServerTest(unittest.TestCase):
    def test_ask_and_compare(self):
        seen = []

        class Handler(BaseHTTPRequestHandler):
            def reply(self, body):
                data = json.dumps(body).encode()
                self.send_response(200)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_GET(self):
                self.reply({"data": [{"id": "m"}]})

            def do_POST(self):
                req = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                seen.append(req)
                text = "这です" if req["seed"] == 0 else "はい。"
                self.reply({"choices": [{"message": {"content": text}, "finish_reason": "stop"}], "usage": {"completion_tokens": 3}})

            def log_message(self, *_):
                pass

        srv = HTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        self.addCleanup(srv.server_close)
        self.addCleanup(srv.shutdown)
        with tempfile.TemporaryDirectory() as d:
            out, md, text = Path(d) / "a.jsonl", Path(d) / "p.md", io.StringIO()
            with contextlib.redirect_stdout(text):
                self.assertEqual(J.main(["ask", "--out", str(out), "--url", f"http://127.0.0.1:{srv.server_port}", "--repeat", "2"]), 0)
                self.assertEqual(J.main(["compare", str(out), str(out), "--side-by-side", str(md)]), 0)
            self.assertEqual(len(seen), 2 * len(J.QUESTIONS))
            self.assertIs(seen[0]["enable_thinking"], False)
            self.assertIn("1 (2.5%)", text.getvalue())
            self.assertEqual(md.read_text(encoding="utf-8").count("\n## "), 2 * len(J.QUESTIONS))
            with self.assertRaises(SystemExit):
                J.main(["ask", "--out", str(out), "--url", f"http://127.0.0.1:{srv.server_port}"])


if __name__ == "__main__":
    unittest.main()
