#!/usr/bin/env python3
"""Checks what a pack says, not how fast: facts recalled from long Japanese chats, and tool calls (docs/turing.md, "Behavior").

  python3 tools/turing_behavior.py MODEL.basalt [--before ENGINE] [-- SERVER_ARGS...]

recall   A chat of each of --lengths tokens, with tools offered as an agent offers them, holds eight facts from its start to its
         end among look-alikes. Three turns ask for four facts, for the other four, and to save one with a tool. "reused" is the
         share of the chat the second and third turn took from the conversation cache.
tools    Requests with one right call each, a run of several turns on files kept in memory, and one without a call. Each comes
         three times: whole, streamed, and streamed with thinking on. "broken" is a reply no client can use: an HTTP error, a
         call cut off or left as text, arguments that are no JSON or break the tool's schema. "other" is a sound reply that is
         not the one asked for. --before repeats this part with the engine of an earlier build, under this tree's server.

Every start gets turning_prompt.py's `everyday` flags and SERVER_ARGS, on 127.0.0.1 (--port). It writes to no model file, runs
nothing the model writes, and refuses to start while the card is in use. summary.txt, results.json (with every reply) and the
logs go to OUT (default turing-behavior-DATE)."""
from __future__ import annotations

import argparse
import json
import random
import re
import sys
import time
import unicodedata
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import turing_prompt as P

TEXT, INT, BOOL = {"type": "string"}, {"type": "integer"}, {"type": "boolean"}


def tool(name: str, about: str, required: dict, optional: dict | None = None, **more) -> dict:
    return {"type": "function", "function": {"name": name, "description": about, "parameters": {
        "type": "object", "properties": {**required, **(optional or {})}, "required": list(required), **more}}}


TOOLS = [
    tool("terminal", "Runs a shell command.", {"command": TEXT}, {"timeout": INT, "workdir": TEXT}),
    tool("read_file", "Reads a text file.", {"path": TEXT},
         {"offset": {**INT, "description": "first line, from 1"}, "limit": {**INT, "description": "number of lines"}}),
    tool("write_file", "Writes a file, replacing what it holds.", {"path": TEXT, "content": TEXT}),
    tool("patch", "Replaces a string in a file. An empty new_string deletes old_string.",
         {"path": TEXT, "old_string": TEXT, "new_string": TEXT}, {"replace_all": BOOL}),
    tool("search_files", "Searches file contents by regular expression.", {"pattern": TEXT},
         {"path": TEXT, "file_glob": TEXT, "limit": INT}),
    tool("web_search", "Searches the web.", {"query": TEXT}, {"limit": INT}),
    tool("get_weather", "The weather of one city.", {"city": TEXT}),
    tool("todo_list", "Writes the to-do list.", {"todos": {"type": "array", "items": {
        "type": "object", "properties": {"id": TEXT, "content": TEXT,
                                         "status": {**TEXT, "enum": ["pending", "in_progress", "completed"]}},
        "required": ["id", "content", "status"]}}}, {"merge": BOOL}),
    tool("memory_save", "Saves one fact.", {"key": TEXT, "value": TEXT}),
    tool("set_label", "Labels a message. An empty label takes the label off.",
         {"message_id": INT, "label": {**TEXT, "enum": ["", "重要", "あとで"]}}),
    tool("add_event", "Adds an event to the calendar.", {"event": {
        "type": "object", "properties": {"title": TEXT, "date": {**TEXT, "description": "YYYY-MM-DD"},
                                         "start": {**TEXT, "description": "HH:MM"}, "end": {**TEXT, "description": "HH:MM"},
                                         "place": TEXT},
        "required": ["title", "date", "start", "end", "place"]}}),
    tool("set_training", "Sets how a model is trained.", {"learning_rate": {"type": "number"}, "epochs": INT}),
    tool("set_version", "Sets a package's version.", {"package": TEXT, "version": {"$ref": "#/$defs/Version"}},
         **{"$defs": {"Version": {**TEXT, "description": "such as 2.4"}}}),
]
# a long tool list, each tool with bounded lists, as a client with many servers behind it sends
MANY = TOOLS + [tool(f"service{i}_update", f"Updates the records of service {i}.", {"record_id": TEXT}, {
    f"{x}_{i}": {"type": "array", "items": TEXT, "minItems": 0, "maxItems": 50} for x in ("tags", "owners", "links", "notes")})
    for i in range(40)]

LINE = '進捗 100% 🎉 <b>完了</b> & "確認済み" \\ C:\\temp'
CONFIG = {"app/config.json": '{\n  "port": 8080,\n  "debug": true\n}\n'}


def is_greeting(code) -> bool:
    try:
        compile(code, "hello.py", "exec")           # parsed, never run
    except (SyntaxError, ValueError):
        return False
    return "def greet" in code and "こんにちは" in code


# name, request, the calls wanted (an argument is a value or a test of it); None: the run on CONFIG
CASES = [
    ("read some lines", "src/app.py の10行目から20行だけ読んでください。",
     [("read_file", {"path": "src/app.py", "offset": 10, "limit": 20})]),
    ("delete with an empty text", "config.py から次の1行を patch で取り除いてください。new_string は空文字列にします。\n\nDEBUG = True",
     [("patch", {"path": "config.py", "old_string": lambda v: v.strip() == "DEBUG = True", "new_string": ""})]),
    ("write an empty file", "logs/.gitkeep という、中身が空のファイルを作ってください。",
     [("write_file", {"path": "logs/.gitkeep", "content": ""})]),
    ("empty choice", "メッセージ42のラベルを外してください。", [("set_label", {"message_id": 42, "label": ""})]),
    ("list of objects", "やることリストに次の3つを、idは上から1、2、3、状態はすべてpendingで登録してください。\n牛乳を買う\n部屋の掃除\n請求書の送付",
     [("todo_list", {"todos": [{"id": str(i + 1), "content": x, "status": "pending"}
                               for i, x in enumerate(("牛乳を買う", "部屋の掃除", "請求書の送付"))]})]),
    ("object with five keys", "予定を追加してください。題名は「定例会議」、2027年1月15日の13:00から14:30まで、場所は「第2会議室」です。",
     [("add_event", {"event": {"title": "定例会議", "date": "2027-01-15", "start": "13:00", "end": "14:30", "place": "第2会議室"}})]),
    ("small number", "学習率 1e-05、エポック数 3 で学習を設定してください。", [("set_training", {"learning_rate": 1e-05, "epochs": 3})]),
    ("text that looks like a number", "パッケージ core のバージョンを 1.10 にしてください。",
     [("set_version", {"package": "core", "version": "1.10"})]),
    ("code", 'hello.py を作ってください。関数 greet(name) が f"こんにちは、{name}さん" を返し、実行すると greet("世界") の結果を表示するだけの内容です。',
     [("write_file", {"path": "hello.py", "content": is_greeting})]),
    ("symbols and emoji", "memo.txt に次の1行をそのまま書いてください。\n\n" + LINE, [("write_file", {"path": "memo.txt", "content": LINE})]),
    ("two calls", "東京と大阪の天気を、2つの呼び出しで同時に調べてください。",
     [("get_weather", {"city": lambda v: "東京" in v}), ("get_weather", {"city": lambda v: "大阪" in v})]),
    ("one of 53 tools", "src/app.py の10行目から20行だけ読んでください。",
     [("read_file", {"path": "src/app.py", "offset": 10, "limit": 20})]),
    ("no call", "ありがとうございました。今日の作業はここまでにします。", []),
    ("several turns", "app/config.json の port を 9090 に変えてください。変更後にファイルを読んで確かめ、結果を一文で教えてください。", None),
]
WAYS = ((False, False), (True, False), (True, True))        # streamed, thinking

FACTS = 8
PEOPLE = "佐藤 鈴木 高橋 田中 伊藤 渡辺 山本 中村 小林 加藤 吉田 山田 松本 井上 木村 清水".split()
PLACES = "本社 横浜支店 仙台工場 神戸倉庫 札幌営業所 福岡支店 研究棟 物流センター".split()
ITEMS = "梱包材 検査用の治具 見本帳 交換用の電池 案内板 予備の配線 清掃用品 測定器 名札 工具箱 断熱材 照明器具".split()
DID = "を{n}個受け取った を{n}個発送した の在庫を数えると{n}個だった を{n}個注文した を{n}個だけ返品した".split()
KINDS = {
    "{}倉庫の入室番号": ["第" + x for x in "一二三四五六七八九"],
    "{}さんの内線番号": PEOPLE,
    "{}計画の合い言葉": "朝霧 白樺 流星 若葉 潮騒 銀嶺 藍染 夕凪".split(),
    "{}の型番": "主軸ポンプ 吸気ファン 冷却ユニット 制御盤 搬送ベルト 圧力計 昇降機 集塵機".split(),
}
WORDS = [a + b for a in "青い 古い 静かな 丸い 走る 眠る".split() for b in "カモメ 灯台 時計 太鼓 望遠鏡 スイカ".split()]


def fact_value(kind: str, rng) -> str:
    if "合い言葉" in kind:
        return rng.choice(WORDS)
    if "型番" in kind:
        return f"{rng.choice('ABCDEFGHJK')}{rng.choice('LMNPQRSTX')}-{rng.randrange(100, 1000)}{rng.choice('ABCDEF')}"
    return str(rng.randrange(1000, 10000))


def facts_of(rng) -> tuple[list, list]:
    """(the facts asked for, look-alikes never asked for): two and two of each kind, all names and values apart."""
    asked, others, used = [], [], set()
    for kind, names in KINDS.items():
        for i, name in enumerate(rng.sample(names, 4)):
            while (value := fact_value(kind, rng)) in used:
                pass
            used.add(value)
            (asked if i < 2 else others).append((kind.format(name), value))
    rng.shuffle(asked)
    return asked, others


def diary(rng, lines: int = 8) -> str:
    out = []
    for _ in range(lines):
        did = rng.choice(DID).format(n=rng.randrange(2, 400))
        out.append(rng.choice(P.SENTENCES) if rng.random() < 0.3 else
                   f"{rng.randrange(1, 13)}月{rng.randrange(1, 29)}日、{rng.choice(PLACES)}で{rng.choice(PEOPLE)}さんが{rng.choice(ITEMS)}{did}。")
    return "\n".join(out)


def long_chat(length: int, count) -> tuple[list, list]:
    """(messages of at most `length` tokens by `count`, facts): the facts lie evenly from the start to the end."""
    rng = random.Random(length)
    asked, others = facts_of(rng)
    head = {"role": "system", "content": "あなたは記録係です。利用者の記録を覚え、聞かれたことに記録のとおり答えます。"}

    def chat(blocks: list) -> list:
        told = list(blocks)
        for i, (key, value) in enumerate(asked):
            for (k, v), at in (((key, value), (i + 0.5) / FACTS), (others[i], (i + 0.15) / FACTS)):
                n = int(at * len(told))
                told[n] += f"\n覚えておいてください。{k}は「{v}」です。"
        out = [head]
        for i, text in enumerate(told):
            out += [{"role": "user", "content": f"記録{i + 1}です。\n{text}"}, {"role": "assistant", "content": "記録しました。"}]
        return out

    blocks = [diary(rng) for _ in range(24)]
    total = count(chat(blocks))
    a_block = (total - count(chat(blocks[:12]))) / 12
    blocks += [diary(rng) for _ in range(int((length - total) / a_block) + 2)]
    while len(blocks) > 1 and (over := count(chat(blocks)) - length) > 0:
        del blocks[-max(1, int(over / a_block)):]
    return chat(blocks), asked


class Broken(Exception):
    """A reply no client can use."""


def ask(server, messages: list, tools: list, seed: int, stream=False, think=False, max_tokens=1024) -> dict:
    """{text, thinking, calls: [(id, name, arguments' text)], finish, usage, timings} of one chat completion."""
    body = {"model": server.model, "messages": messages, "tools": tools, "seed": seed, "stream": stream,
            "max_tokens": max_tokens + 8192 * think, **P.SAMPLING, "enable_thinking": think}
    if stream:
        body["stream_options"] = {"include_usage": True}
    r = urllib.request.Request(server.url + "/v1/chat/completions", data=json.dumps(body).encode(),
                               headers={"Content-Type": "application/json"})
    out = {"text": "", "thinking": "", "calls": [], "finish": None, "usage": {}, "timings": {}}
    try:
        with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(r, timeout=900) as f:
            if stream:
                parts = [json.loads(x[5:]) for x in f if x.startswith(b"data:") and x[5:].strip() != b"[DONE]"]
            else:
                parts = [json.load(f)]
    except urllib.error.HTTPError as e:
        raise Broken(f"HTTP {e.code}: {e.read().decode('utf-8', 'replace')[:300]}") from None
    calls: dict[int, list] = {}
    for p in parts:
        if p.get("error"):
            raise Broken(f"error in the stream: {p['error']}")
        out["usage"], out["timings"] = p.get("usage") or out["usage"], p.get("timings") or out["timings"]
        for c in p.get("choices") or []:
            m = c.get("delta" if stream else "message") or {}
            out["text"] += m.get("content") or ""
            out["thinking"] += m.get("reasoning_content") or ""
            out["finish"] = c.get("finish_reason") or out["finish"]
            for i, t in enumerate(m.get("tool_calls") or []):
                have = calls.setdefault(t.get("index", i), ["", "", ""])
                fn = t.get("function") or {}
                have[0], have[1] = t.get("id") or have[0], have[1] + (fn.get("name") or "")
                have[2] += fn.get("arguments") or ""
    out["calls"] = [tuple(calls[i]) for i in sorted(calls)]
    return out


def breaks(schema: dict, value, root: dict) -> str | None:
    """How `value` breaks the schema (the keywords TOOLS uses), or None."""
    if ref := schema.get("$ref"):
        schema = root["$defs"][ref.rsplit("/", 1)[1]]
    kind = schema.get("type")
    right = {"string": lambda v: isinstance(v, str), "boolean": lambda v: isinstance(v, bool),
             "integer": lambda v: isinstance(v, int) and not isinstance(v, bool),
             "number": lambda v: isinstance(v, (int, float)) and not isinstance(v, bool),
             "array": lambda v: isinstance(v, list), "object": lambda v: isinstance(v, dict)}[kind]
    if not right(value):
        return f"{json.dumps(value, ensure_ascii=False)[:60]} is no {kind}"
    if "enum" in schema and value not in schema["enum"]:
        return f"{value!r} is no choice"
    if kind == "array":
        return next((b for v in value if (b := breaks(schema["items"], v, root))), None)
    if kind == "object":
        if missing := [k for k in schema["required"] if k not in value]:
            return f"{missing[0]} is missing"
        known = schema["properties"]
        return next((f"{k}: {b}" for k, v in value.items() if k in known and (b := breaks(known[k], v, root))), None)
    return None


def sound_calls(r: dict, tools: list) -> list[tuple[str, dict]]:
    """The reply's calls with their arguments read; Broken when a client could not use the reply."""
    if r["finish"] == "length":
        raise Broken("cut off by max_tokens")
    if m := re.search(r"</?(tool_call|function|parameter)\b", r["text"]):
        raise Broken(f"call markup in the text: {r['text'][max(0, m.start() - 20):][:100]!r}")
    schemas = {t["function"]["name"]: t["function"]["parameters"] for t in tools}
    out = []
    for _, name, text in r["calls"]:
        try:
            given = json.loads(text)
        except ValueError:
            raise Broken(f"{name}: the arguments are no JSON: {text[:100]!r}") from None
        if name not in schemas:
            raise Broken(f"no tool is called {name!r}")
        if b := breaks(schemas[name], given, schemas[name]):
            raise Broken(f"{name}: {b}")
        out.append((name, given))
    if bool(out) != (r["finish"] == "tool_calls"):
        raise Broken(f"{len(out)} calls with finish_reason {r['finish']!r}")
    return out


def matches(given: tuple, wanted: tuple) -> bool:
    (name, args), (want_name, want) = given, wanted

    def same(have, value) -> bool:
        if callable(value):
            return isinstance(have, str) and value(have)
        return have.removesuffix("\n") == value if isinstance(have, str) and isinstance(value, str) else have == value
    return name == want_name and all(k in args and same(args[k], v) for k, v in want.items())


def shown(calls: list) -> str:
    return "; ".join(f"{n}({json.dumps(a, ensure_ascii=False)})" for n, a in calls) or "no call"


def run_tool(files: dict, name: str, a: dict) -> str:
    """The file tools on `files`; nothing leaves this process."""
    if name == "write_file":
        files[a["path"]] = a["content"]
        return "ok"
    if name not in ("read_file", "patch", "search_files"):
        return f"error: {name} is not available here"
    if name == "search_files":
        return "\n".join(f"{p}: {x}" for p, t in files.items() for x in t.splitlines() if a["pattern"] in x) or "no match"
    if a["path"] not in files:
        return f"error: no such file: {a['path']}"
    text = files[a["path"]]
    if name == "read_file":
        first = max(1, a.get("offset") or 1) - 1
        return "\n".join(text.splitlines()[first:first + (a.get("limit") or 2000)])
    if text.count(a["old_string"]) != 1:
        return "error: old_string must occur exactly once"
    files[a["path"]] = text.replace(a["old_string"], a["new_string"])
    return "ok"


def several_turns(server, request: str, seed: int, stream: bool, think: bool, replies: list) -> str | None:
    """Runs the file task to its last reply; None when the file came out as asked, else what did not."""
    files, messages = dict(CONFIG), [{"role": "user", "content": request}]
    for _ in range(8):
        r = ask(server, messages, TOOLS, seed, stream, think)
        replies.append(r)
        calls = sound_calls(r, TOOLS)
        if not calls:
            try:
                done = json.loads(files["app/config.json"]) == {"port": 9090, "debug": True}
            except ValueError:
                done = False
            return None if done and len(messages) > 1 else f"the file holds {files['app/config.json']!r}"
        turn = {"role": "assistant", "content": r["text"] or None, "tool_calls": [
            {"id": i, "type": "function", "function": {"name": n, "arguments": t}} for i, n, t in r["calls"]]}
        if r["thinking"]:
            turn["reasoning_content"] = r["thinking"]
        messages += [turn, *({"role": "tool", "tool_call_id": c[0], "content": run_tool(files, *call)}
                             for c, call in zip(r["calls"], calls, strict=True))]
    return "no end after 8 turns"


def check_tools(server, out: dict):
    """Fills out["tools"]: a row a case and way, with its verdict (ok, other or broken), what was wrong and the replies."""
    rows = out["tools"] = []
    for w, (stream, think) in enumerate(WAYS):
        for i, (name, request, wanted) in enumerate(CASES):
            tools, replies, seed = MANY if len(MANY) == int((re.findall(r"of (\d+) tools", name) or [0])[0]) else TOOLS, [], 100 * w + i
            try:
                if wanted is None:
                    why = several_turns(server, request, seed, stream, think, replies)
                else:
                    replies.append(ask(server, [{"role": "user", "content": request}], tools, seed, stream, think))
                    calls = sound_calls(replies[0], tools)
                    left = [c for c in calls if not any(matches(c, x) for x in wanted)]
                    why = None if not left and len(calls) == len(wanted) and all(
                        any(matches(c, x) for c in calls) for x in wanted) else shown(calls)
                verdict = "other" if why else "ok"
            except (Broken, OSError, ValueError, KeyError) as e:
                verdict, why = "broken", str(e) or type(e).__name__
            rows.append({"case": name, "stream": stream, "think": think, "verdict": verdict, "why": why, "replies": replies})
        said = [r["verdict"] for r in rows[-len(CASES):]]
        print(f"  {'streamed' if stream else 'whole'}{', thinking' if think else ''}: {said.count('ok')} of {len(said)} as asked, "
              f"{said.count('broken')} broken", flush=True)


def plain(text: str) -> str:
    return re.sub(r"\s", "", unicodedata.normalize("NFKC", text))


def check_recall(server, lengths: list, out: dict):
    """Fills out["recall"]: a row a length with the facts missed and how the tool call and the cache went."""
    rows = out["recall"] = []

    def count(messages: list) -> int:
        chat = {"messages": messages, "tools": TOOLS, "enable_thinking": False}
        return len(server.tokens(P.http(server.url + "/apply-template", chat)["prompt"]))
    for length in lengths:
        messages, facts = long_chat(length, count)
        row = {"length": length, "missed": [], "saved": None, "replies": [], "why": None}
        rows.append(row)
        try:
            for part in (range(FACTS // 2), range(FACTS // 2, FACTS)):
                lines = "\n".join(f"{n + 1}. {facts[i][0]}" for n, i in enumerate(part))
                messages.append({"role": "user", "content": "これまでの記録から、次の値を答えてください。番号ごとに1行で、値だけを書いてください。\n" + lines})
                r = ask(server, messages, TOOLS, 1)
                row["replies"].append(r)
                messages.append({"role": "assistant", "content": r["text"]})
                said = dict(re.findall(r"^\s*(\d)\s*[.)．、:：]\s*(.*)$", r["text"], re.M))
                for n, i in enumerate(part):
                    line = said.get(str(n + 1), "")
                    if plain(facts[i][1]) not in plain(line):
                        row["missed"].append({"fact": i, "key": facts[i][0], "wanted": facts[i][1], "said": line or r["text"][:80]})
            key, value = facts[0]
            messages.append({"role": "user", "content": f"{key}を memory_save で保存してください。key は「{key}」、value は値だけにします。"})
            r = ask(server, messages, TOOLS, 1)
            row["replies"].append(r)
            calls = sound_calls(r, TOOLS)
            row["saved"] = len(calls) == 1 and matches(calls[0], ("memory_save", {"value": lambda v, value=value: plain(v) == plain(value)}))
            if not row["saved"]:
                row["why"] = shown(calls)
        except (Broken, OSError, ValueError, KeyError) as e:
            row["why"] = "broken: " + (str(e) or type(e).__name__)
        print("  " + recall_line(row), flush=True)


def recall_line(row: dict) -> str:
    asked = FACTS // 2 * min(2, len(row["replies"]))
    t = [r["timings"] for r in row["replies"]]
    read = [(x.get("cache_n") or 0, x.get("prompt_n") or 0) for x in t]
    again = [c / (c + n) for c, n in read[1:] if c + n]
    length = row["replies"][0]["usage"].get("prompt_tokens") if t else None
    return (f"{length or row['length']:>7,} tokens: {asked - len(row['missed'])} of {FACTS} facts, tool call "
            f"{'ok' if row['saved'] else 'NOT as asked'}"
            + (f"; read in {t[0].get('prompt_ms', 0) / 1000:.1f} s" if t else "")
            + (f", reused {' and '.join(f'{100 * x:.0f}%' for x in again)}" if again else ""))


def table(results: dict) -> str:
    out = []
    if rows := results.get("now", {}).get("recall"):
        out.append("recall")
        for row in rows:
            out.append("  " + recall_line(row))
            out += [f"      {m['key']} ({100 * (m['fact'] + 0.5) / FACTS:.0f}% in): wanted {m['wanted']}, got {m['said'][:60]!r}" for m in row["missed"]]
            if row["why"]:
                out.append(f"      {row['why'][:200]}")
    engines = [k for k in results if results[k].get("tools")]
    if engines:
        out += ["", f"{'tool calls as asked, of ' + str(len(WAYS)):34}" + "".join(f"{x:>16}" for x in engines)]
        for name, *_ in CASES:
            cells = []
            for e in engines:
                said = [r["verdict"] for r in results[e]["tools"] if r["case"] == name]
                cells.append(f"{said.count('ok')}" + (f" ({said.count('broken')} broken)" if "broken" in said else ""))
            out.append(f"  {name:32}" + "".join(f"{c:>16}" for c in cells))
        for e in engines:
            out += [f"  {e}, {r['case']}, {'streamed' if r['stream'] else 'whole'}{' thinking' if r['think'] else ''}: "
                    f"{r['verdict']}: {r['why'][:160]}" for r in results[e]["tools"] if r["verdict"] != "ok"]
    return "\n".join(out).lstrip("\n")


def parse(argv: list[str]) -> argparse.Namespace:
    extra = []
    if "--" in argv:
        cut = argv.index("--")
        argv, extra = argv[:cut], argv[cut + 1:]
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model", type=Path)
    ap.add_argument("--before", type=Path, metavar="ENGINE")
    ap.add_argument("--lengths", default="8000,16000,32000,48000,62000", help="tokens a chat, none: no recall part")
    ap.add_argument("--port", type=int, default=8097)
    ap.add_argument("--start-timeout", type=float, default=900, metavar="SECONDS")
    ap.add_argument("--basalt", type=Path, default=ROOT / "bin" / "basalt")
    ap.add_argument("--out", type=Path, default=Path(time.strftime("turing-behavior-%Y%m%d-%H%M%S")))
    a = ap.parse_args(argv)
    a.extra = extra
    try:
        a.lengths = [] if a.lengths == "none" else [int(x) for x in a.lengths.split(",")]
    except ValueError:
        ap.error("--lengths: numbers with commas between them, or none")
    if any(n < 6000 or n > 63000 for n in a.lengths):
        ap.error("--lengths from 6000 to 63000")
    for p in (a.model, a.basalt, *([a.before] if a.before else [])):
        if not p.is_file():
            ap.error(f"{p} is no file")
    return a


def main(argv=None) -> int:
    a = parse(sys.argv[1:] if argv is None else argv)
    used = P.card_used_mib()
    if used is not None and used > P.USED_MIB:
        print(f"the card has {used} MiB in use: stop the running server first", file=sys.stderr)
        return 2
    a.out.mkdir(parents=True, exist_ok=True)
    out, t0 = a.out.resolve(), time.monotonic()
    results, failed = {}, []
    try:
        for name, engine in (("now", a.basalt), *([("before", a.before)] if a.before else [])):
            print(f"\n=== {name} ({time.strftime('%H:%M:%S')}) {engine}", flush=True)
            server, results[name] = None, {}
            try:
                server = P.Server([str(engine.resolve()), "serve", str(a.model.resolve()), *P.BASE, "--host", "127.0.0.1", "--port",
                                   str(a.port), *a.extra, *P.setting("everyday")], a.port, out / f"server-{name}.log", a.start_timeout)
                server.chat("こんにちは。", 64, 1)      # the first reply after a start loads kernels
                check_tools(server, results[name])
                if name == "now" and a.lengths:
                    check_recall(server, a.lengths, results[name])
            except (OSError, RuntimeError, KeyError, ValueError) as e:
                print(f"  FAILED: {e}", flush=True)
                failed.append(name)
            finally:
                if server:
                    server.stop()
                    server.keep_engine_log(out / f"engine-{name}.log")
                P.wait_card_free(P.USED_MIB, 60)
            (out / "results.json").write_text(json.dumps(results, ensure_ascii=False, indent=1), encoding="utf-8")
    except KeyboardInterrupt:
        print("\nstopped; what was checked so far:")
    text = table(results) or "nothing was checked"
    if failed:
        text += f"\n\nfailed: {', '.join(failed)}"
    (out / "summary.txt").write_text(text + "\n", encoding="utf-8")
    print(f"\n=== summary ({(time.monotonic() - t0) / 60:.0f} minutes)\n{text}\n\nsummary: {out / 'summary.txt'}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
