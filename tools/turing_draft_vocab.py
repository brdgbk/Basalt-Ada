#!/usr/bin/env python3
"""Fits Qwen4's draft vocabulary to Japanese and times whether that helps (docs/turing.md, "Draft vocabulary").

  python3 tools/turing_draft_vocab.py MODEL.basalt [--lists LIST] [--stop-below PCT] [-- SERVER_ARGS...]
  python3 tools/turing_draft_vocab.py --again DIR      the tables of a finished run once more

The MTP drafter proposes only tokens of the pack's list and up to 512 tokens the conversation brought up, and reads one head row
for each of them at every draft step. So a list can cost speed in two ways: by lacking tokens, and by being long. Packs differ:
the repository's data/draft-vocab/qwen4-mtp.txt holds 24,000 tokens, chosen from English requests and coding sessions; an older
pack holds 40,282 and an added tier of 65,774, which is read for 32 windows after one of its tokens came. One run, with
turing_prompt.py's `everyday` flags:

  1. The model answers 36 of the 180 Japanese requests below. The tool counts the tokens the list lacked when they came and
     the rows a draft step read. The run ends here when a list without gaps could give less than --stop-below percent (2) and
     the pack's list is no longer than one and a half times the repository's.
  2. The model answers the rest, and new lists are written to OUT as int32 ids:
       short    the repository's list and the tokens of these replies, in one tier
       ship     the repository's list as it is
       add      the pack's list and the tokens of these replies it lacks
       tier     the pack's list, and those tokens in the added tier
       shortN, addN, tierN     only the N most used of the tokens
  3. The pack's list, each new list and the pack's list again answer other questions, which no list saw: 20 in Japanese, 3 in
     English, 3 for code and 3 for tool calls, --rounds times each. A change is the mean over the questions of the reply
     rate's change from the pack's two starts, with its standard error.

A list changes what is proposed, not what the model accepts: sampled replies keep the model's distribution, and with a seed
they can still read differently. To use a list, add `--draft-vocab FILE` to the server's flags; without it the pack's is back."""
from __future__ import annotations

import argparse
import json
import math
import statistics
import struct
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import turing_prompt as P  # noqa: E402
from japanese_check import QUESTIONS  # noqa: E402

CONTEXT_ROWS, PROMPT_ROWS = 512, 384     # kDraftCtxRows and kDraftCtxPromptRows of decode/mtp/common.hpp
TIER_WINDOWS = 32                        # how long the added tier is read after one of its tokens (MtpDrafter::draft_rows)
FIRST_LOOK = 36                          # replies before the first decision
SHIPPED = ROOT / "data" / "draft-vocab" / "qwen4-mtp.txt"
LISTS = ("short", "ship", "add", "tier")
KINDS = (
    "{}について、初めての人にもわかるように説明してください。",
    "{}でよくある失敗と、その防ぎ方を教えてください。",
    "{}を題材に、登場人物が二人出てくる短い物語を書いてください。",
    "{}の良い点と悪い点を、箇条書きで比べてください。",
    "{}について、家族と話す自然な会話の例を書いてください。",
    "{}の歴史や移り変わりを、年代順にまとめてください。",
    "{}に関する社内向けのお知らせ文を、丁寧な文体で作ってください。",
    "{}を始めたい人に向けて、手順を番号つきで教えてください。",
    "{}について、賛成と反対の両方の立場から論じてください。",
    "{}の要点を表に整理して、最後に一言でまとめてください。",
    "{}について、専門家へのインタビュー記事を書いてください。",
    "{}に関する質問を五つ考えて、それぞれに答えてください。",
)
TOPICS = """\
家庭菜園
電気自動車
図書館の利用
地震への備え
将棋
健康診断
和紙づくり
食品の保存
町内会の役員
オンライン会議
火山の噴火
犬のしつけ
年賀状
自転車の整備
選挙の仕組み
海外出張の準備
日本酒
子どもの読書
高速道路の運転
データベースの設計
茶道
賃貸契約
宇宙探査
水泳の練習
地方の鉄道
裁判員制度
写真の撮り方
介護保険
発酵食品
プログラミングの勉強
落語
マンションの修繕
台風の進み方
バイオリンの練習
確定申告
漁業の仕事
人工知能の活用
温泉旅館
古い家の改修
スマートフォンの設定
奈良時代の都
マラソン大会
半導体の製造
ごみの分別
俳句
病院での受付
風力発電
就職の面接
伝統工芸の後継者
ネットワークの障害対応
野球の観戦
郷土料理
個人情報の保護
小学校の授業参観
登山の装備
中古車の購入
絵画の鑑賞
睡蓮の育て方
商店街の活性化
在庫の管理""".splitlines()
CODE = (
    "CSVを読み込んで、列ごとの平均と欠損の数を表示するPythonのスクリプトを、日本語のコメントつきで書いてください。",
    "C++で、スレッドから安全に使える固定長のキューを実装してください。使い方の例もつけてください。",
    "次の関数の問題点を指摘して、直したコードを示してください。\n\n```python\ndef last(items, n):\n    out = []\n"
    "    for i in range(len(items) - n, len(items) + 1):\n        out.append(items[i])\n    return out\n```",
)
TOOL_ASKS = (
    "src/server.pyを読んで、どのポートで待ち受けるか調べてください。",
    "二つの日付の間の日数を数える関数と、そのテストを、days.pyとtest_days.pyに書いてください。",
    "ディスクの空きを調べて、大きいファイルを上から十個並べるコマンドを実行してください。",
)


def tool(name: str, what: str, **fields) -> dict:
    return {"type": "function", "function": {"name": name, "description": what, "parameters": {
        "type": "object", "properties": {k: {"type": "string", "description": v} for k, v in fields.items()},
        "required": list(fields)}}}


TOOLS = [tool("read_file", "Read a text file", path="Path of the file"),
         tool("write_file", "Write a text file", path="Path of the file", content="The whole new content"),
         tool("run_command", "Run a shell command", command="The command line")]
GROUPS = {
    "Japanese": [(q, {}) for q in QUESTIONS],
    "English": [(q, {}) for q in P.ENGLISH],
    "code": [(q, {}) for q in CODE],
    "tool calls": [(q, {"tools": TOOLS}) for q in TOOL_ASKS],
}


def requests() -> list[str]:
    """180 Japanese requests, each topic in three kinds; every run of 12 holds every kind."""
    return [KINDS[(i + i // len(TOPICS) * 5) % len(KINDS)].format(TOPICS[i % len(TOPICS)]) for i in range(3 * len(TOPICS))]


# ---- the lists ------------------------------------------------------------------------------------------------------

def tiers(ids: list[int]) -> tuple[list[int], list[int]]:
    """The base and the added tier: they part where the ids descend."""
    cut = next((i for i in range(1, len(ids)) if ids[i] < ids[i - 1]), len(ids))
    return ids[:cut], ids[cut:]


def pack_list(model: Path) -> list[int]:
    from model_file import ModelFile
    raw = ModelFile(str(model)).read("mtp/draft_vocab")
    return list(struct.unpack(f"<{len(raw) // 4}i", raw))


def shipped_list() -> list[int]:
    return [int(x) for line in SHIPPED.read_text().splitlines() if not line.startswith("#") for x in line.split()]


def make_list(name: str, pack: list[int], shipped: list[int], used: Counter) -> list[int]:
    """The ids of a new list in file order."""
    kind = name.rstrip("0123456789")
    old = shipped if kind in ("short", "ship") else pack
    base, added = tiers(old)
    have = set(old)
    more = [] if kind == "ship" else [t for t, _ in used.most_common() if t not in have][:int(name[len(kind):] or len(used))]
    if kind != "tier":
        return sorted([*base, *more]) + added
    added = sorted([*added, *more])
    if added and added[0] > base[-1]:
        raise RuntimeError("every added id is above the base tier: the file could not tell the tiers apart")
    return base + added


def follow(prompt: list[int], reply: list[int], ids: list[int], per_window: float) -> tuple[int, int]:
    """How many of the reply's tokens the drafter could not propose when they came, as far as the text shows (neither in a
    tier being read nor in the prompt or the reply before them), and how many came while the added tier was read. The model's
    own likely tokens take context rows too, so the drafter can know a few more, or fewer when they fill the rows."""
    base, added = map(set, tiers(ids))
    rows: set[int] = set()
    for t in reversed(prompt):
        if t not in base and t not in added and len(rows) < PROMPT_ROWS:
            rows.add(t)
    lacked = active = 0
    left = 0.0                          # tokens until the added tier is left again
    for t in reply:
        active += left > 0
        if t in added:
            lacked += left <= 0
            left = TIER_WINDOWS * per_window
        else:
            left -= 1
            if t not in base and t not in rows:
                lacked += 1
                if len(rows) < CONTEXT_ROWS:
                    rows.add(t)
    return lacked, active


def shares(rows: list[dict], ids: list[int]) -> tuple[float, float]:
    """follow() over all replies, as shares of their tokens."""
    q = P.reply_rate([r["timings"] for r in rows])
    windows = sum(r["timings"].get("decode_windows") or 0 for r in rows)
    per_window = q["tokens"] / windows if windows else 1.0
    each = [follow(r["prompt"], r["reply"], ids, per_window) for r in rows]
    n = max(1, sum(len(r["reply"]) for r in rows))
    return sum(x[0] for x in each) / n, sum(x[1] for x in each) / n


def rows_read(ids: list[int], active: float) -> int:
    """The head rows of a draft step, on average."""
    base, added = tiers(ids)
    return round(len(base) + CONTEXT_ROWS + active * len(added))


def most_gain(share: float, timings: list[dict]) -> float:
    """The most a list without gaps could speed replies up. A token the drafter lacks always ends a window. Had it been known,
    it would have been kept at best as often as the other tokens are, and each one kept saves a window."""
    kept = sum(t.get("draft_n_accepted") or 0 for t in timings) / max(1, sum(t.get("decode_windows") or 0 for t in timings))
    saved = min(0.9, share * kept / max(1e-9, 1 - share))
    return 1 / (1 - saved) - 1


# ---- the run --------------------------------------------------------------------------------------------------------

def collect(server, asked: list[str], first: int, a) -> list[dict]:
    rows = []
    for i, q in enumerate(asked, first):
        r = server.reply(q, a.reply_tokens, 50000 + i)
        text = r["choices"][0]["message"].get("content") or ""
        rows.append({"prompt": server.prompt_tokens(q), "reply": server.tokens(text), "text": text, "timings": r["timings"]})
        if (i + 1) % 12 == 0:
            print(f"  {i + 1} replies", flush=True)
    return rows


def answer(server, a) -> dict:
    """The held-out questions' timings by group, one row a question and round; the Japanese ones with their tokens."""
    server.chat("こんにちは。", 64, 1)      # the first reply after a start loads kernels
    out = {g: [] for g in GROUPS}
    for round_ in range(a.rounds):
        for g, items in GROUPS.items():
            for i, (q, more) in enumerate(items):
                r = server.reply(q, a.reply_tokens, 1000 + 100 * round_ + i, **more)
                row = {"timings": r["timings"]}
                if g == "Japanese":
                    text = r["choices"][0]["message"].get("content") or ""
                    row |= {"prompt": server.prompt_tokens(q), "reply": server.tokens(text), "text": text}
                out[g].append(row)
    for g, rows in out.items():
        q = P.reply_rate([r["timings"] for r in rows])
        print(f"  {g}: {P.cell(q['tok_s'], '.1f')} tok/s, {P.percent(q['kept'])} of the drafts kept", flush=True)
    return out


def speed(row: dict) -> float | None:
    t = row["timings"]
    return t["predicted_n"] / t["predicted_ms"] if t["predicted_n"] >= 16 and t["predicted_ms"] else None


def change(rows: list[dict], refs: list[list[dict]]) -> tuple[float, float] | None:
    """The mean change of the reply rate over the questions, and its standard error, in percent."""
    logs = []
    for i, r in enumerate(rows):
        now, then = speed(r), [speed(x[i]) for x in refs]
        if now and all(then):
            logs.append(math.log(now) - statistics.mean(map(math.log, then)))
    if len(logs) < 2:
        return None
    return 100 * statistics.mean(logs), 100 * statistics.stdev(logs) / math.sqrt(len(logs))


def table(results: dict, lists: dict[str, list[int]]) -> str:
    refs = [k for k in ("pack", "pack-again") if k in results]
    out = []
    for g in GROUPS:
        out.append(f"\n{g + ' replies':20}{'tok/s':>8}{'change':>17}{'ms/window':>11}{'drafts kept':>13}{'drafts/window':>15}"
                   + (f"{'not in list':>13}{'rows a step':>13}" if g == "Japanese" else ""))
        for name, r in results.items():
            q = P.reply_rate([x["timings"] for x in r[g]])
            # each of the pack's starts against the other one: what the numbers move by themselves
            of = [k for k in refs if k != name] if name in refs else refs
            c = change(r[g], [results[k][g] for k in of]) if of else None
            line = (f"{name:20}{P.cell(q['tok_s'], '.1f'):>8}{'-' if c is None else f'{c[0]:+.1f}% +/- {c[1]:.1f}':>17}"
                    f"{P.cell(q['window_ms'], '.2f'):>11}{P.percent(q['kept']):>13}{P.cell(q['drafts'], '.2f'):>15}")
            if g == "Japanese":
                ids = lists[name.removesuffix("-again")]
                lacked, active = shares(r[g], ids)
                line += f"{P.percent(lacked):>13}{rows_read(ids, active):>13,}"
            out.append(line)
    return "\n".join(out).lstrip("\n")


def verdict(results: dict, out: Path) -> str:
    refs = [results[k] for k in ("pack", "pack-again") if k in results]
    best = None
    for name, r in results.items():
        if name.startswith("pack"):
            continue
        c = change(r["Japanese"], [x["Japanese"] for x in refs])
        worse = [g for g in GROUPS if g != "Japanese" and (d := change(r[g], [x[g] for x in refs])) and d[0] < -max(1.0, 2 * d[1])]
        if c and c[0] > max(1.0, 2 * c[1]) and not worse and (best is None or c[0] > best[1]):
            best = (name, c[0])
    if best is None:
        return "no list made Japanese replies clearly faster without slowing the others: keep the pack's"
    return f"the best list is {best[0]} ({best[1]:+.1f}% in Japanese). To use it, add: --draft-vocab {out / (best[0] + '.i32')}"


def again(folder: Path) -> int:
    saved = json.loads((folder / "results.json").read_text(encoding="utf-8"))
    print(f"=== summary of {folder}\n{saved['look']}\n")
    if saved["results"]:
        print(table(saved["results"], saved["lists"]) + "\n\n" + verdict(saved["results"], folder.resolve()))
    return 0


def parse(argv: list[str]) -> argparse.Namespace:
    extra = []
    if "--" in argv:
        cut = argv.index("--")
        argv, extra = argv[:cut], argv[cut + 1:]
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model", type=Path, nargs="?")
    ap.add_argument("--again", type=Path, metavar="DIR")
    ap.add_argument("--lists", default="short,ship", metavar="LIST",
                    help="new lists to time: short, ship, add, tier, shortN, addN, tierN")
    ap.add_argument("--stop-below", type=float, default=2.0, metavar="PCT", help="0 goes on whatever the first look says")
    ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument("--reply-tokens", type=int, default=400)
    ap.add_argument("--port", type=int, default=8097)
    ap.add_argument("--start-timeout", type=float, default=900, metavar="SECONDS")
    ap.add_argument("--basalt", type=Path, default=ROOT / "bin" / "basalt")
    ap.add_argument("--out", type=Path, default=Path(time.strftime("turing-draft-vocab-%Y%m%d-%H%M%S")))
    a = ap.parse_args(argv)
    a.extra = extra
    if a.again:
        return a
    if a.model is None:
        ap.error("which MODEL.basalt?")
    a.names = a.lists.split(",")
    if bad := [n for n in a.names if n.rstrip("0123456789") not in LISTS or n.startswith("ship") and n != "ship"]:
        ap.error(f"--lists {','.join(bad)}: the lists are {', '.join(LISTS)}, shortN, addN and tierN")
    if a.rounds < 1 or a.reply_tokens < 32:
        ap.error("--rounds from 1, --reply-tokens from 32")
    for p, what in ((a.model, "the model"), (a.basalt, "the engine")):
        if not p.is_file():
            ap.error(f"{what} {p} is no file")
    return a


def main(argv=None) -> int:
    a = parse(sys.argv[1:] if argv is None else argv)
    if a.again:
        return again(a.again)
    used_mib = P.card_used_mib()
    if used_mib is not None and used_mib > P.USED_MIB:
        print(f"the card has {used_mib} MiB in use: stop the running server first", file=sys.stderr)
        return 2
    pack, shipped = pack_list(a.model), shipped_list()
    lists = {"pack": pack}
    a.out.mkdir(parents=True, exist_ok=True)
    out, t0 = a.out.resolve(), time.monotonic()
    print(f"model {a.model.name}; the pack's list holds {len(pack):,} tokens ({', '.join(f'{len(t):,}' for t in tiers(pack) if t)} "
          f"by tier), the repository's {len(shipped):,}", flush=True)
    results: dict = {}
    look = ""

    def start(name: str):
        flags = [] if name.startswith("pack") else ["--draft-vocab", str(out / f"{name}.i32")]
        print(f"\n=== {name} ({time.strftime('%H:%M:%S')}) {' '.join(flags)}", flush=True)
        return P.Server([str(a.basalt.resolve()), "serve", str(a.model.resolve()), *P.BASE, "--host", "127.0.0.1",
                         "--port", str(a.port), *a.extra, *P.setting("everyday"), *flags], a.port, out / f"server-{name}.log",
                        a.start_timeout)

    def save():
        (out / "results.json").write_text(json.dumps({"look": look, "lists": lists, "results": results}, ensure_ascii=False),
                                          encoding="utf-8")

    server, failed = None, []
    try:
        server = start("pack")          # its log is written again when it is timed
        server.chat("こんにちは。", 64, 1)
        asked, listed = requests(), set(pack)
        rows = collect(server, asked[:FIRST_LOOK], 0, a)
        share, active = shares(rows, pack)
        gain = 100 * most_gain(share, [r["timings"] for r in rows])
        look = (f"the pack's list lacked {100 * share:.1f}% of the tokens of {len(rows)} Japanese replies when they came: "
                f"a list without gaps could make them about {gain:.1f}% faster at most\n"
                f"a draft step read {rows_read(pack, active):,} rows on average (the added tier {100 * active:.0f}% of the time); "
                f"the repository's list takes {rows_read(shipped, 0):,}")
        print("  " + look.replace("\n", "\n  "), flush=True)
        save()
        if gain < a.stop_below and len(pack) <= 1.5 * len(shipped):
            print(f"\n=== summary\n{look}\nno gap worth {a.stop_below:g}% and no long list, so no list was made: the list is not "
                  "what holds Japanese back. --stop-below 0 goes on all the same.")
            return 0
        rows += collect(server, asked[FIRST_LOOK:], FIRST_LOOK, a)
        used = Counter(t for r in rows for t in r["reply"])
        look += (f"\n{sum(used.values())} tokens of {len(rows)} replies hold {len(used)} different ones, "
                 f"{sum(t not in listed for t in used)} of them not in the pack's list")
        print("  " + look.splitlines()[-1], flush=True)
        (out / "replies.jsonl").write_text("".join(json.dumps({"question": q, "reply": r["text"]}, ensure_ascii=False) + "\n"
                                                   for q, r in zip(asked, rows, strict=True)), encoding="utf-8")
        for name in a.names:
            lists[name] = make_list(name, pack, shipped, used)
            (out / f"{name}.i32").write_bytes(struct.pack(f"<{len(lists[name])}i", *lists[name]))
        save()
        for name in ["pack", *a.names, "pack-again"]:     # every one from a new start: the experts on the card follow the replies
            server.stop()
            P.wait_card_free(P.USED_MIB, 60)
            try:
                server = start(name)
                results[name] = answer(server, a)
            except (OSError, RuntimeError, KeyError, ValueError) as e:
                print(f"  FAILED: {e}", flush=True)
                failed.append(name)
            save()
    except KeyboardInterrupt:
        print("\nstopped; what was measured so far:")
    finally:
        if server:
            server.stop()
    text = look
    if results:
        text += "\n\n" + table(results, lists) + "\n\n" + verdict(results, out)
    if failed:
        text += f"\n\nfailed: {', '.join(failed)}"
    (out / "summary.txt").write_text(text + "\n", encoding="utf-8")
    print(f"\n=== summary ({(time.monotonic() - t0) / 60:.0f} minutes)\n{text}\n\nsummary: {out / 'summary.txt'}")
    return 1 if failed or not results else 0


if __name__ == "__main__":
    sys.exit(main())
