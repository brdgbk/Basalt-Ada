#!/usr/bin/env python3
"""Times how fast Qwen4 on a Turing card reads prompts and replies, one server start a setting (docs/turing.md, "Prompts").

  python3 tools/turing_prompt.py MODEL.basalt [--only LIST] [--before ENGINE] [-- SERVER_ARGS...]
  python3 tools/turing_prompt.py --again DIR      the tables of a finished run once more, from its results.json and logs

  everyday        --kv int8 --drafter mtp --max-context 65536 --ple-io direct --prefill-cpu-share 1
                  --exp prefill_cpu_rows=144
  before          everyday with the engine of --before: a build of an earlier commit
  cpuN[-readM]    everyday with --exp prefill_cpu_rows=N (and --short-read M): the prompt's experts are split between the CPU
                  and the link so that both end together, one copy over the link counted as N rows on the CPU
  original, share1    everyday without its last two flags, and without the last one
  SETTING+ADDED   the setting with one or more of these: ahead (--exp read_ahead=1), q8 (--exp hc_q8=1),
                  workersN (--pool-workers N)
  SETTING-again   the setting once more, last: how far the first one moved is the noise and drift of the numbers

By default: everyday, its additions, everyday-again; with --before, before first and last.

Each start answers six Japanese and three English questions (thinking off, temperature 0.7, top_p 0.8: the reply rate, the
share of drafts kept and the ms a decode window), --reply-rounds times each, then reads prompts of about 100 to 3000 tokens,
--rounds times each. The prompts are the same for every setting and each begins its own way, so none is read from the
conversation cache. The times are the engine's own (`timings`).

It starts its own servers on 127.0.0.1 (--port) and stops them; it refuses to start while the card is in use. The table,
results.json and every server and engine log go to OUT (default turing-prompt-DATE)."""
from __future__ import annotations

import argparse
import json
import os
import random
import re
import signal
import statistics
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from japanese_check import QUESTIONS

BASE = ["--kv", "int8", "--drafter", "mtp", "--max-context", "65536", "--ple-io", "direct"]
SHARE = ["--prefill-cpu-share", "1"]
ROWS = "prefill_cpu_rows"
SETTINGS = {"everyday": [*SHARE, "--exp", f"{ROWS}=144"], "original": [], "share1": SHARE}
SETTINGS["before"] = SETTINGS["everyday"]
ADDED = {"ahead": ["--exp", "read_ahead=1"], "q8": ["--exp", "hc_q8=1"]}
DEFAULT = ("everyday", "everyday+ahead", "everyday+q8", "everyday+ahead+q8", "everyday+ahead+q8+workers11")
LENGTHS = (100, 500, 1000, 2000, 3000)
SAMPLING = {"temperature": 0.7, "top_p": 0.8, "enable_thinking": False}
ASKED = (1, 2, 5, 6, 10, 13)            # of QUESTIONS, for the reply rate
ENGLISH = (
    "Explain to a friend how a refrigerator keeps food cold, and why the back of it feels warm.",
    "Write a Python function that merges overlapping intervals, with a short docstring and three tests.",
    "Write the opening of a short story about a lighthouse keeper who receives a letter addressed to someone else.",
)
USED_MIB = 1000                         # more than this in use on the card before a start: something else runs on it
ENDING = "\n\n以上を一文でまとめてください。"
SENTENCES = """\
港の朝市では、獲れたばかりのアジとイカが氷の上に並び、常連の料理人が値段を交渉していた。
新しい図書館は四階建てで、地下の書庫には明治時代の新聞が保存されている。
祖母の作る味噌汁には、必ず庭でとれた三つ葉が浮かんでいた。
データベースの索引を見直したところ、検索の応答時間は半分以下になった。
台風の進路が東にそれたため、週末の運動会は予定どおり開かれる見込みだ。
この電車は次の駅で特急の通過を待つため、六分ほど停車します。
契約書の第八条には、解約を希望する場合は三十日前までに書面で通知すると書かれている。
標高二千メートルを過ぎると森林が途切れ、低い草と岩だけの景色に変わった。
彼女は大学で海洋生物学を学び、いまは水族館でクラゲの飼育を担当している。
半導体の工場では、わずかなほこりも製品の不良につながるため、空気の流れまで管理している。
将棋の対局は深夜まで続き、最後は一分将棋の末に先手が勝った。
パン生地は室温で一時間ほど発酵させ、二倍にふくらんだらガスを抜きます。
市役所の窓口は、木曜日だけ午後七時まで受け付けています。
古い灯台の螺旋階段を上ると、海峡を行き交う船が一望できた。
来期の予算案では、広告費を減らして人材の育成に回すことが提案された。
火星の表面には、かつて水が流れた跡とみられる地形がいくつも見つかっている。
隣の家の犬は、郵便配達のバイクの音を聞くと決まって二回だけ吠える。
地震のあとはガスの元栓を閉め、避難するときはブレーカーも落としてください。
小説の主人公は、記憶を失ったまま見知らぬ町の駅に降り立つ。
この薬は食後に水で飲み、飲み忘れても二回分を一度に飲まないでください。
棚田の景観を守るため、地元の高校生が毎年田植えを手伝っている。
会議の議事録は、決定事項と担当者と期限の三つを必ず書くようにしましょう。
冬の日本海側では、湿った季節風が山にぶつかって大量の雪を降らせる。
彼は古いカメラを修理し、フィルムで家族の写真を撮り続けている。
為替が一円動くだけで、この会社の利益は年間で数億円変わるという。
陶芸の教室では、最初に土をよく練って中の空気を抜くことを教わる。
高速道路の工事に伴い、来月から夜間の通行止めが十日間続きます。
渡り鳥は星の位置や地球の磁気を手がかりに、何千キロも旅をすると考えられている。
面接では、失敗した経験とそこから学んだことを具体的に話すとよい。
寺の境内にある銀杏は樹齢四百年といわれ、秋には地面が黄色に染まる。
通信が途切れたときは、端末を再起動してから設定を確認してください。
江戸の町では、火事を防ぐために広い道や空き地が各所に設けられた。
バスケットボールの試合は、残り三秒の逆転シュートで決着がついた。
山間の温泉宿では、夕食に川魚の塩焼きと山菜の天ぷらが出された。
人工知能の判断には理由が見えにくいものがあり、説明のしやすさが課題になっている。
保険の種類は多いが、まず自分に必要な保障の範囲を整理することが大切だ。
新幹線の車窓から、雪をかぶった富士山がはっきりと見えた。
子どもたちは段ボールで秘密基地を作り、夕方まで夢中で遊んでいた。
バイオリンの音色は、使われる木材や塗料によっても微妙に変わる。
商店街の空き店舗を使って、若い職人たちが小さな工房を開いた。
水道管の老朽化が進み、全国で計画的な取り替えが求められている。
彼の講演は、宇宙飛行士としての訓練の厳しさから始まった。
玉ねぎは弱火でじっくり炒めると、甘みが引き出されて飴色になる。
裁判所は、契約の内容が十分に説明されていなかったと判断した。
夜の博物館を懐中電灯で巡る催しは、申し込みが初日で埋まった。
自転車で通勤を始めてから、朝の頭がすっきりするようになった。
植物は光合成で二酸化炭素を取り込み、酸素と糖を作り出す。
引っ越しの荷造りは、使う回数の少ない物から始めると効率がよい。
村の祭りでは、太鼓の音に合わせて大きな山車がゆっくりと坂を上る。
ソフトウェアの更新には、安全上の問題を直す修正が含まれています。
母の手帳には、三十年分の家計の記録が細かい字で残されていた。
砂漠の夜は急に冷え込み、昼との温度差が四十度を超えることもある。
翻訳では、言葉だけでなく背景にある文化まで伝える工夫が必要になる。
映画の撮影は雨で中断し、俳優たちは古い倉庫で出番を待っていた。
円周率の計算は、古代から多くの数学者が挑んできた題材である。
工事現場では、朝礼で当日の危険な作業を全員で確認している。
港町の坂道には石畳が残り、洋館の窓から明かりがもれていた。
介護の現場では、記録を電子化して職員の負担を減らす試みが広がっている。
蜂が減ると果物の受粉が進まず、農家の収穫にも影響が出る。
彼女は長い手紙を書き終えると、封をせずに机の引き出しへしまった。
""".splitlines()


def setting(name: str) -> list[str] | None:
    """The flags of a setting beside BASE, or None for a name that is none."""
    base, *added = name.removesuffix("-again").split("+")
    if m := re.fullmatch(r"cpu(\d+)(?:-read(\d+))?", base):
        flags = [*SHARE, *(["--short-read", m[2]] if m[2] else []), "--exp", f"{ROWS}={m[1]}"]
    elif (flags := SETTINGS.get(base)) is None:
        return None
    for x in added:
        if m := re.fullmatch(r"workers(\d+)", x):
            flags = [*flags, "--pool-workers", m[1]]
        elif x in ADDED:
            flags = [*flags, *ADDED[x]]
        else:
            return None
    return flags


def engine(name: str, a) -> Path:
    return a.before if name.removesuffix("-again").split("+")[0] == "before" else a.basalt


def http(url: str, body: dict | None = None, timeout: float = 600) -> dict:
    r = urllib.request.Request(url, data=None if body is None else json.dumps(body).encode(),
                               headers={"Content-Type": "application/json"})
    with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(r, timeout=timeout) as f:
        return json.load(f)


def card_used_mib() -> int | None:
    """What the first NVIDIA card has in use, or None where nvidia-smi does not say."""
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=30).stdout.split()
        return int(out[0])
    except (OSError, ValueError, IndexError, subprocess.TimeoutExpired):
        return None


def prompt_text(length: int, round_: int, count) -> str:
    """A prompt of at most `length` tokens by `count` (its length as the model reads it), the same for every setting."""
    rng = random.Random(length * 100 + round_)
    pool, body = [], f"覚え書き{length}の{round_ + 1}。"
    while count(body + ENDING) < length:
        if not pool:
            pool = SENTENCES + QUESTIONS
            rng.shuffle(pool)
        body += pool.pop()
    lo, hi = 0, len(body)               # the longest start of `body` that still fits
    while lo < hi:
        mid = (lo + hi + 1) // 2
        lo, hi = (mid, hi) if count(body[:mid] + ENDING) <= length else (lo, mid - 1)
    return body[:lo] + ENDING


class Server:
    """One `basalt serve` on this machine, started and stopped by this run."""

    def __init__(self, command: list[str], port: int, log: Path, start_s: float):
        self.url, self.log = f"http://127.0.0.1:{port}", log
        self.out = open(log, "wb")
        self.stamp = time.strftime("%m-%d %H:%M:%S")
        self.proc = subprocess.Popen(command, stdout=self.out, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, cwd=ROOT,
                                     start_new_session=True)
        try:
            self.wait_ready(start_s)
        except BaseException:
            self.stop()
            raise

    def text(self) -> str:
        return self.log.read_text(encoding="utf-8", errors="replace")

    def wait_ready(self, start_s: float):
        end = time.monotonic() + start_s
        while time.monotonic() < end:
            if self.proc.poll() is not None:
                tail = "\n".join(self.text().splitlines()[-25:])
                raise RuntimeError(f"the server stopped with exit code {self.proc.returncode}:\n{tail}")
            try:
                h = http(self.url + "/health", timeout=5)
                if h.get("loaded") and not h.get("loading"):
                    self.model = http(self.url + "/v1/models", timeout=30)["data"][0]["id"]
                    return
            except (OSError, ValueError):
                pass
            time.sleep(0.5)
        raise RuntimeError(f"the server was not ready after {start_s:.0f} s; see {self.log}")

    def reply(self, text: str, max_tokens: int, seed: int, **more) -> dict:
        """The whole answer to a chat whose only message is `text`."""
        r = http(self.url + "/v1/chat/completions", {
            "model": self.model, "messages": [{"role": "user", "content": text}], "max_tokens": max_tokens, "seed": seed,
            **SAMPLING, **more})
        if not r.get("timings"):
            raise RuntimeError("the reply carries no `timings`; is this server older than the sm75 branch?")
        return r

    def chat(self, text: str, max_tokens: int, seed: int) -> dict:
        return self.reply(text, max_tokens, seed)["timings"]

    def tokens(self, text: str) -> list[int]:
        return http(self.url + "/tokenize", {"content": text})["tokens"]

    def prompt_tokens(self, text: str) -> list[int]:
        """The tokens of a chat whose only message is `text`, as the model reads it."""
        chat = {"messages": [{"role": "user", "content": text}], "enable_thinking": False}
        return self.tokens(http(self.url + "/apply-template", chat)["prompt"])

    def count(self, text: str) -> int:
        return len(self.prompt_tokens(text))

    def stop(self):
        for sig, wait in ((signal.SIGINT, 60), (signal.SIGTERM, 20), (signal.SIGKILL, 20)):
            if self.proc.poll() is not None:
                break
            try:
                os.killpg(self.proc.pid, sig) if sig == signal.SIGKILL else self.proc.send_signal(sig)
                self.proc.wait(wait)
            except (ProcessLookupError, subprocess.TimeoutExpired):
                pass
        self.out.close()

    def keep_engine_log(self, to: Path):
        """This start's lines of the engine log: the server adds to one file a model, whatever start or day wrote it."""
        m = re.search(r"\[server\] engine log: (.+)", self.text())
        if m and (ROOT / m.group(1).strip()).is_file():
            lines = (ROOT / m.group(1).strip()).read_text(encoding="utf-8", errors="replace").splitlines(keepends=True)
            before = [i for i, x in enumerate(lines) if re.match(r"\d\d-\d\d \d\d:\d\d:\d\d ", x) and x[:14] < self.stamp]
            to.write_text("".join(lines[before[-1] + 1 if before else 0:]), encoding="utf-8")


PARTS = re.compile(r"prompt read parts: (\d+) tokens, (\d+) chunks; lend ([\d.]+) ms, run ([\d.]+) ms \(routing waits ([\d.]+), "
                   r"CPU waits ([\d.]+), end waits ([\d.]+), draft layer ([\d.]+), n-gram ([\d.]+), other (-?[\d.]+)\); experts: "
                   r"(\d+) resident, (\d+) copied \((\d+) ahead, (\d+) of them used\), (\d+) on the CPU with (\d+) rows")
PART_NAMES = ("tokens", "chunks", "lend", "run", "routing", "cpu wait", "end", "draft", "n-gram", "other", "resident",
              "copied", "ahead", "used", "on cpu", "cpu rows")


def read_parts(log: str, lengths) -> dict:
    """The engine's own account of its batched reads: the median of each part for the reads of about each length."""
    rows: dict[int, list] = {n: [] for n in lengths}
    for m in PARTS.finditer(log):
        v = [float(x) for x in m.groups()]
        n = min(lengths, key=lambda n: abs(n - v[0]))
        if 0.9 * n <= v[0] <= n:
            rows[n].append(v)
    return {n: dict(zip(PART_NAMES, map(statistics.median, zip(*r)), strict=True)) for n, r in rows.items() if r}


def parts_table(results: dict, lengths) -> str:
    """Where each batched read's time went; "outside" is what the engine's prompt time holds beside the lending and the run."""
    times = ("lend", "routing", "cpu wait", "end", "draft", "n-gram", "other", "outside")
    counts = ("resident", "copied", "ahead", "used", "on cpu", "cpu rows")
    out = [f"{'read parts, ms':24}" + "".join(f"{c:>9}" for c in times + counts)]
    for name, r in results.items():
        for n in lengths:
            if p := r.get("parts", {}).get(n):
                p = {**p, "outside": median_ms(r, n) - p["lend"] - p["run"]}
                out.append(f"{f'{name} {n}':24}" + "".join(f"{p[c]:>9.0f}" for c in times + counts))
    return "\n".join(out) if len(out) > 1 else ""


def reply_rate(rows: list[dict]) -> dict:
    ms, n = sum(t["predicted_ms"] for t in rows), sum(t["predicted_n"] for t in rows)
    offered, kept = sum(t.get("draft_n") or 0 for t in rows), sum(t.get("draft_n_accepted") or 0 for t in rows)
    windows = sum(t.get("decode_windows") or 0 for t in rows)
    return {"tokens": n, "tok_s": 1000 * n / ms if ms else None, "kept": kept / offered if offered else None,
            "drafts": offered / windows if windows else None, "window_ms": ms / windows if windows else None}


def measure(server: Server, prompts: dict, a) -> dict:
    """One start's numbers. The first start makes the prompts, before anything is timed, so no read waits on it."""
    for key in ((n, r) for n in a.lengths for r in range(a.rounds)):
        if key not in prompts:
            prompts[key] = prompt_text(*key, server.count)
    server.chat(QUESTIONS[0], 64, 1)    # the first reply after a start loads kernels
    replies = {"Japanese": [], "English": []}
    for round_ in range(a.reply_rounds):
        for lang, asked in (("Japanese", [QUESTIONS[q] for q in ASKED]), ("English", ENGLISH)):
            replies[lang] += [server.chat(q, a.reply_tokens, 1000 + 100 * round_ + i) for i, q in enumerate(asked)]
    rates = {lang: reply_rate(rows) for lang, rows in replies.items()}
    for lang, rate in rates.items():
        print(f"  {lang} replies: {cell(rate['tok_s'], '.1f')} tok/s, {percent(rate['kept'])} of the drafts kept, "
              f"{cell(rate['window_ms'], '.2f')} ms a window", flush=True)
    reads: dict[int, list] = {n: [] for n in a.lengths}
    for round_ in range(a.rounds):
        for n in a.lengths:
            t = server.chat(prompts[n, round_], 16, 1)
            reads[n].append(t)
            if t["cache_n"] > 16:
                print(f"  note: {t['cache_n']} of {t['cache_n'] + t['prompt_n']} tokens came from the cache", flush=True)
        print(f"  round {round_ + 1}: " + ", ".join(f"{reads[n][-1]['prompt_n']} tokens {reads[n][-1]['prompt_ms']:.0f} ms"
                                                     for n in a.lengths), flush=True)
    return {"rates": rates, "replies": replies, "reads": reads}


def cell(v, spec: str) -> str:
    return "-" if v is None else format(v, spec)


def percent(v) -> str:
    return "-" if v is None else f"{100 * v:.1f}%"


def median_ms(result: dict, n: int) -> float:
    return statistics.median(t["prompt_ms"] for t in result["reads"][n])


def references(results: dict) -> list[str]:
    """What the changes are from: the first setting, or the mean of its two runs."""
    first = next(iter(results))
    return [k for k in (first, f"{first}-again") if k in results]


def table(results: dict, lengths) -> str:
    """The medians a setting, each with its change from the reference."""
    refs = references(results)
    wide = max(16, *(len(k) for k in results)) + 1
    out = [f"{'prompt read, ms':{wide}}" + "".join(f"{f'{n} tokens':>16}" for n in lengths)]
    for name, r in results.items():
        cells = []
        for n in lengths:
            ms, ref = median_ms(r, n), statistics.mean(median_ms(results[k], n) for k in refs)
            cells.append(f"{f'{ms:.0f}' + ('' if name in refs else f' ({100 * (ms / ref - 1):+.0f}%)'):>16}")
        out.append(f"{name:{wide}}" + "".join(cells))
    if len(refs) == 2:
        out.append(f"{'drift':{wide}}" + "".join(
            f"{f'{100 * (median_ms(results[refs[1]], n) / median_ms(results[refs[0]], n) - 1):+.0f}%':>16}" for n in lengths))
    for lang in next(iter(results.values())).get("rates", {}):
        out.append(f"\n{lang + ' replies':{wide}}{'tok/s':>16}{'ms/window':>18}{'drafts kept':>14}{'drafts/window':>16}")
        rates = {k: r["rates"][lang] for k, r in results.items()}

        def change(name: str, key: str, spec: str, rates=rates) -> str:
            v, of = rates[name][key], [rates[k][key] for k in refs]
            if v is None or None in of or name in refs:
                return cell(v, spec)
            return f"{v:{spec}} ({100 * (v / statistics.mean(of) - 1):+.1f}%)"
        for name, q in rates.items():
            out.append(f"{name:{wide}}{change(name, 'tok_s', '.1f'):>16}{change(name, 'window_ms', '.2f'):>18}"
                       f"{percent(q['kept']):>14}{cell(q['drafts'], '.2f'):>16}")
        if len(refs) == 2 and all(rates[k][key] for k in refs for key in ("tok_s", "window_ms")):
            out.append(f"{'drift':{wide}}" + "".join(
                f"{f'{100 * (rates[refs[1]][key] / rates[refs[0]][key] - 1):+.1f}%':>{w}}"
                for key, w in (("tok_s", 16), ("window_ms", 18))))
    if parts := parts_table(results, lengths):
        out.append("\n" + parts)
    return "\n".join(out)


def again(folder: Path) -> int:
    """The tables of a finished run. Its engine logs may each hold the starts before it too (runs up to 09b0669)."""
    results = json.loads((folder / "results.json").read_text(encoding="utf-8"))
    earlier = ""
    for name, r in results.items():
        r["reads"] = {int(n): t for n, t in r["reads"].items()}
        if "reply" in r:                # a run before the English questions
            r["rates"] = {"Japanese": {"window_ms": None, **r["reply"]}}
        r["parts"] = {}
        if (log := folder / f"engine-{name}.log").is_file():
            text = log.read_text(encoding="utf-8", errors="replace")
            r["parts"] = read_parts(text.removeprefix(earlier), r["reads"])
            earlier = text
    print(f"=== summary of {folder}\n{table(results, list(next(iter(results.values()))['reads']))}")
    return 0


def parse(argv: list[str]) -> argparse.Namespace:
    extra = []
    if "--" in argv:
        cut = argv.index("--")
        argv, extra = argv[:cut], argv[cut + 1:]
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model", type=Path, nargs="?")
    ap.add_argument("--again", type=Path, metavar="DIR", help="only print the tables of the run in DIR, counted afresh")
    ap.add_argument("--only", metavar="LIST", help="settings with commas between them; changes are from the first")
    ap.add_argument("--before", type=Path, metavar="ENGINE", help="the engine of `before`, a build of an earlier commit")
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--lengths", default=",".join(map(str, LENGTHS)), metavar="N,N")
    ap.add_argument("--reply-rounds", type=int, default=2)
    ap.add_argument("--reply-tokens", type=int, default=400)
    ap.add_argument("--port", type=int, default=8097)
    ap.add_argument("--start-timeout", type=float, default=900, metavar="SECONDS")
    ap.add_argument("--basalt", type=Path, default=ROOT / "bin" / "basalt")
    ap.add_argument("--out", type=Path, default=Path(time.strftime("turing-prompt-%Y%m%d-%H%M%S")))
    a = ap.parse_args(argv)
    a.extra = extra
    if a.again:
        if not (a.again / "results.json").is_file():
            ap.error(f"--again {a.again}: no results.json there")
        return a
    if a.model is None:
        ap.error("which MODEL.basalt?")
    try:
        a.lengths = [int(n) for n in a.lengths.split(",")]
    except ValueError:
        ap.error(f"--lengths {a.lengths}: numbers with commas between them")
    if min(a.lengths) < 40 or min(a.rounds, a.reply_rounds) < 1:
        ap.error("--lengths from 40 tokens up, --rounds and --reply-rounds from 1")
    a.names = a.only.split(",") if a.only else (
        ["before", *DEFAULT, "before-again"] if a.before else [*DEFAULT, "everyday-again"])
    if unknown := [n for n in a.names if setting(n) is None]:
        ap.error(f"--only {','.join(unknown)}: the settings are cpuN, cpuN-readM, {', '.join(SETTINGS)}, "
                 f"each with any of +{', +'.join(ADDED)}, +workersN and -again")
    if a.before is None and any(engine(n, a) is None for n in a.names):
        ap.error("`before` needs --before ENGINE")
    for p, what in ((a.model, "the model"), (a.basalt, "the engine"), *([(a.before, "the engine before")] if a.before else [])):
        if not p.is_file():
            ap.error(f"{what} {p} is no file")
    return a


def wait_card_free(limit: int, seconds: float) -> int | None:
    end = time.monotonic() + seconds
    while (used := card_used_mib()) is not None and used > limit and time.monotonic() < end:
        time.sleep(1)
    return used


def main(argv=None) -> int:
    a = parse(sys.argv[1:] if argv is None else argv)
    if a.again:
        return again(a.again)
    used = card_used_mib()
    if used is not None and used > USED_MIB:
        print(f"the card has {used} MiB in use: stop the running server first, or the memory plan and the numbers are off",
              file=sys.stderr)
        return 2
    a.out.mkdir(parents=True, exist_ok=True)
    out = a.out.resolve()
    commit = subprocess.run(["git", "log", "-1", "--format=%h %s"], cwd=ROOT, capture_output=True, text=True,
                            check=False).stdout.strip()
    head = f"commit {commit}\nmodel {a.model.name}\nsettings {', '.join(a.names)}; {a.rounds} rounds; the median of each length"
    print(head, flush=True)
    results, prompts, failed = {}, {}, []
    try:
        for name in a.names:
            print(f"\n=== {name} ({time.strftime('%H:%M:%S')}) {' '.join(setting(name))}", flush=True)
            command = [str(engine(name, a).resolve()), "serve", str(a.model.resolve()), *BASE, "--host", "127.0.0.1",
                       "--port", str(a.port), *a.extra, *setting(name)]
            server = None
            try:
                server = Server(command, a.port, out / f"server-{name}.log", a.start_timeout)
                results[name] = measure(server, prompts, a)
            except (OSError, RuntimeError, KeyError, ValueError) as e:
                more = e.read().decode("utf-8", "replace")[:500] if isinstance(e, urllib.error.HTTPError) else ""
                print(f"  FAILED: {e} {more}", flush=True)
                failed.append(name)
            finally:
                if server:
                    server.stop()
                    kept = out / f"engine-{name}.log"
                    server.keep_engine_log(kept)
                    if name in results and kept.is_file():
                        results[name]["parts"] = read_parts(kept.read_text(encoding="utf-8", errors="replace"), a.lengths)
                wait_card_free(USED_MIB, 60)
            (out / "results.json").write_text(json.dumps(results, ensure_ascii=False, indent=1), encoding="utf-8")
    except KeyboardInterrupt:
        print("\nstopped; what was measured so far:")
    text = head + "\n\n" + (table(results, a.lengths) if results else "nothing was measured")
    if failed:
        text += f"\n\nfailed: {', '.join(failed)}"
    (out / "summary.txt").write_text(text + "\n", encoding="utf-8")
    print(f"\n=== summary\n{text}\n\nsummary: {out / 'summary.txt'}")
    return 1 if failed or not results else 0


if __name__ == "__main__":
    sys.exit(main())
