#!/usr/bin/env python3
"""Asks a running server the same Japanese questions and counts the replies with text that is not Japanese.

  python3 tools/japanese_check.py ask --out old.jsonl       # with the first model served
  python3 tools/japanese_check.py ask --out new.jsonl       # with the second one served
  python3 tools/japanese_check.py compare old.jsonl new.jsonl [--side-by-side pairs.md]

Counted per reply, outside code blocks, `code` and addresses:
  simplified  a Chinese character GB 2312 has and JIS X 0208 lacks (这, 们, 为). Simplified forms Japanese shares (国, 会) and
              the few JIS holds for other words (机, 从) are not seen, so the count is a lower bound.
  hangul      a Korean letter.
  english     a lowercase Latin word of 3 letters or more the question does not hold. Technical words and units count
              too, so read the examples before the number.

The questions, seeds and sampling are the same for both models. The sampling is the one Qwen4-35B-A3B-ja-clean's card
measured with (thinking off, temperature 0.7, top_p 0.8, top_k 20, presence_penalty 1.5)."""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

QUESTIONS = [
    "自己紹介をお願いします。どんなことが得意ですか？",
    "最近なかなか寝付けません。今日からできる工夫を教えてください。",
    "江戸時代の参勤交代について、目的と影響をわかりやすく説明してください。",
    "取引先との打ち合わせを来週に延期してもらうお願いのメールを書いてください。",
    "初めてひとり暮らしをします。最初の1か月に必要なものと、気をつけることを教えてください。",
    "量子コンピュータを、中学生にもわかるように説明してください。",
    "冷蔵庫にキャベツと卵と豚肉があります。30分で作れる夕食を提案してください。",
    "雨の日の休日を楽しく過ごす方法を5つ、それぞれ理由をつけて教えてください。",
    "日本の少子化の原因と、これまでの対策の課題を整理してください。",
    "「風の強い夜の灯台」を題材に、短い物語を書いてください。",
    "円安が家計と企業に与える影響を、良い面と悪い面に分けて説明してください。",
    "ノートパソコンの動作が急に遅くなりました。原因の調べ方を順番に教えてください。",
    "友人の結婚式でのスピーチを、3分くらいの長さで考えてください。",
    "桜はなぜ春に一斉に咲くのですか？仕組みを詳しく教えてください。",
    "上司に残業を減らしたいと相談するときの伝え方を、会話の例つきで教えてください。",
    "インフルエンザとふつうの風邪の違いを、表にまとめてください。",
    "はじめて投資を考えています。始める前に知っておくべきことを説明してください。",
    "京都を1泊2日で回る旅行の計画を立ててください。",
    "敬語の「伺う」と「参る」の使い分けを、例文つきで説明してください。",
    "地球温暖化が日本の農業に与える影響について、600字くらいで論じてください。",
]
SAMPLING = {"temperature": 0.7, "top_p": 0.8, "top_k": 20, "presence_penalty": 1.5}
HANGUL = re.compile(r"[\u1100-\u11ff\u3130-\u318f\uac00-\ud7af]+")
KINDS = ("simplified", "hangul", "english")


def simplified(ch: str) -> bool:
    if not "\u4e00" <= ch <= "\u9fff":
        return False
    try:
        ch.encode("gb2312")
    except UnicodeEncodeError:
        return False
    try:
        ch.encode("shift_jis")
    except UnicodeEncodeError:
        return True
    return False


def found(question: str, reply: str) -> dict[str, list[str]]:
    """The pieces of `reply` that are not Japanese, by kind."""
    text = re.sub(r"```.*?(```|\Z)", " ", reply, flags=re.S)
    text = re.sub(r"`[^`\n]*`|https?://\S+|\S+@\S+", " ", text)
    known = {w.lower() for w in re.findall(r"[A-Za-z]+", question)}
    # the whole Latin word counts, so the tail of "Wi-Fi", "iPhone" or "YouTube" is no English word of its own
    latin = re.findall(r"[A-Za-z][A-Za-z'’-]*", text)
    return {
        "simplified": [text[max(0, m.start() - 6):m.end() + 6].replace("\n", " ") for m in re.finditer(r"[\u4e00-\u9fff]", text)
                       if simplified(m.group())],
        "hangul": HANGUL.findall(text),
        "english": [w for w in latin if re.fullmatch(r"[a-z]{3,}", w) and w not in known],
    }


def request(url: str, body: dict | None, key: str | None, timeout: float) -> dict:
    head = {"Content-Type": "application/json", **({"Authorization": f"Bearer {key}"} if key else {})}
    r = urllib.request.Request(url, data=None if body is None else json.dumps(body).encode(), headers=head)
    try:
        with urllib.request.urlopen(r, timeout=timeout) as f:
            return json.load(f)
    except urllib.error.HTTPError as e:
        raise SystemExit(f"{url}: HTTP {e.code}: {e.read().decode('utf-8', 'replace')[:500]}") from None
    except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
        raise SystemExit(f"{url}: {e} (is the server up?)") from None


def ask(a) -> int:
    key = a.api_key_file.read_text().strip() if a.api_key_file else None
    if a.out.exists() and not a.force:
        raise SystemExit(f"{a.out} exists (use --force to overwrite)")
    base = a.url.rstrip("/")
    model = request(base + "/v1/models", None, key, 30)["data"][0]["id"]
    print(f"{base}: {model}; {len(QUESTIONS)} questions, {a.repeat} times each")
    rows, t0 = [], time.time()
    with open(a.out, "w", encoding="utf-8") as f:
        for n in range(a.repeat):
            for i, q in enumerate(QUESTIONS):
                r = request(base + "/v1/chat/completions", {
                    "model": model, "messages": [{"role": "user", "content": q}], "max_tokens": a.max_tokens,
                    "seed": 1000 * n + i, "enable_thinking": False, **SAMPLING}, key, 900)
                c = r["choices"][0]
                row = {"model": model, "question": i, "repeat": n, "finish": c.get("finish_reason"),
                       "reply": c["message"].get("content") or "", "tokens": (r.get("usage") or {}).get("completion_tokens")}
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
                f.flush()
                rows.append(row)
                hit = [k for k, v in found(q, row["reply"]).items() if v]
                print(f"  {len(rows)}/{a.repeat * len(QUESTIONS)}  {row['tokens']} tokens  {' '.join(hit)}", flush=True)
    print(f"{time.time() - t0:.0f} s, written to {a.out}")
    report([(a.out.name, rows)], a.examples)
    return 0


def load(p: Path) -> list[dict]:
    return [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line]


def report(sets, examples: int):
    print(f"\n{'':24}{'replies':>8}{'empty':>7}" + "".join(f"{k:>18}" for k in KINDS))
    for name, rows in sets:
        hits = [found(QUESTIONS[r["question"]], r["reply"]) for r in rows]
        cells = [sum(bool(h[k]) for h in hits) for k in KINDS]
        print(f"{name[:23]:24}{len(rows):8}{sum(not r['reply'].strip() for r in rows):7}"
              + "".join(f"{f'{c} ({100 * c / max(1, len(rows)):.1f}%)':>18}" for c in cells))
    for name, rows in sets:
        for k in KINDS:
            seen = [x for r in rows for x in found(QUESTIONS[r["question"]], r["reply"])[k]]
            if seen:
                print(f"{name}, {k}: " + " / ".join(list(dict.fromkeys(seen))[:examples]))


def compare(a) -> int:
    old, new = load(a.old), load(a.new)
    key = lambda r: (r["question"], r["repeat"])  # noqa: E731
    both = {key(r) for r in old} & {key(r) for r in new}
    if len(both) != len(old) or len(both) != len(new):
        print(f"the {len(both)} replies both files hold are compared (of {len(old)} and {len(new)})")
    old, new = ([r for r in rows if key(r) in both] for rows in (old, new))
    report([(a.old.name, old), (a.new.name, new)], a.examples)
    if a.side_by_side:
        by = {key(r): r for r in new}
        with open(a.side_by_side, "w", encoding="utf-8") as f:
            for r in sorted(old, key=key):
                if r["repeat"] == 0:
                    f.write(f"# {QUESTIONS[r['question']]}\n\n## {a.old.name}\n\n{r['reply']}\n\n## {a.new.name}\n\n{by[key(r)]['reply']}\n\n")
        print(f"\nthe first round's replies side by side: {a.side_by_side}")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="do", required=True)
    p = sub.add_parser("ask")
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--url", default="http://127.0.0.1:8080")
    p.add_argument("--api-key-file", type=Path)
    p.add_argument("--repeat", type=int, default=3)
    p.add_argument("--max-tokens", type=int, default=1024)
    p.add_argument("--force", action="store_true")
    p.set_defaults(run=ask)
    p = sub.add_parser("compare")
    p.add_argument("old", type=Path)
    p.add_argument("new", type=Path)
    p.add_argument("--side-by-side", type=Path)
    p.set_defaults(run=compare)
    for p in sub.choices.values():
        p.add_argument("--examples", type=int, default=12)
    a = ap.parse_args(argv)
    return a.run(a)


if __name__ == "__main__":
    sys.exit(main())
