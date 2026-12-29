#!/usr/bin/env python3
"""Times Qwen4's replies with other drafters than the one in use (docs/turing.md, "Another drafter").

  python3 tools/turing_drafter.py MODEL.basalt OTHER [OTHER ...] [-- SERVER_ARGS...]
  python3 tools/turing_drafter.py --again DIR      the table of a finished run once more

MODEL is the pack in use, with its MTP drafter. OTHER is a drafter the pack holds (dflash2, dmtp) or another .basalt file, which
runs with its own MTP drafter. Every one gets a fresh server with turing_prompt.py's `everyday` flags and SERVER_ARGS: MODEL,
each OTHER, then MODEL once more. Each answers the 29 questions of turing_draft_vocab.py, --rounds times: 20 in Japanese, 3 in
English, 3 for code and 3 for tool calls. A change is the mean over the questions of the reply rate's change from MODEL's two
starts, with its standard error; the lines of those two show what the numbers move by themselves.

It starts its own servers on 127.0.0.1 (--port) and stops them, writes to no model file, and refuses to start while the card is
in use. The table, results.json (with the Japanese replies) and the server and engine logs go to OUT (default
turing-drafter-DATE)."""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import turing_draft_vocab as D
import turing_prompt as P

HELD = ("dflash2", "dmtp")
NOW, AGAIN = "now", "now-again"


def table(results: dict) -> str:
    refs = [k for k in (NOW, AGAIN) if k in results]
    wide = max(20, *(len(k) + 1 for k in results))
    out = []
    for g in D.GROUPS:
        out.append(f"\n{g + ' replies':{wide}}{'tok/s':>8}{'change':>17}{'ms/window':>11}{'drafts kept':>13}{'drafts/window':>15}"
                   f"{'experts on card':>17}")
        for name, r in results.items():
            q = P.reply_rate([x["timings"] for x in r[g]])
            of = [k for k in refs if k != name] if name in refs else refs
            c = D.change(r[g], [results[k][g] for k in of]) if of else None
            out.append(f"{name:{wide}}{P.cell(q['tok_s'], '.1f'):>8}{'-' if c is None else f'{c[0]:+.1f}% +/- {c[1]:.1f}':>17}"
                       f"{P.cell(q['window_ms'], '.2f'):>11}{P.percent(q['kept']):>13}{P.cell(q['drafts'], '.2f'):>15}"
                       f"{P.cell(r.get('experts'), ','):>17}")
    return "\n".join(out).lstrip("\n")


def experts_on_card(log: str) -> int | None:
    found = re.findall(r"(\d+) in the GPU cache", log)
    return int(found[-1]) if found else None


def parse(argv: list[str]) -> argparse.Namespace:
    extra = []
    if "--" in argv:
        cut = argv.index("--")
        argv, extra = argv[:cut], argv[cut + 1:]
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model", type=Path, nargs="?")
    ap.add_argument("others", nargs="*", metavar="OTHER")
    ap.add_argument("--again", type=Path, metavar="DIR")
    ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument("--reply-tokens", type=int, default=400)
    ap.add_argument("--port", type=int, default=8097)
    ap.add_argument("--start-timeout", type=float, default=900, metavar="SECONDS")
    ap.add_argument("--basalt", type=Path, default=ROOT / "bin" / "basalt")
    ap.add_argument("--out", type=Path, default=Path(time.strftime("turing-drafter-%Y%m%d-%H%M%S")))
    a = ap.parse_args(argv)
    a.extra = extra
    if a.again:
        return a
    if a.model is None or not a.others:
        ap.error("which MODEL.basalt, and which OTHER?")
    if a.rounds < 1 or a.reply_tokens < 32:
        ap.error("--rounds from 1, --reply-tokens from 32")
    a.runs = {NOW: (a.model, [])}
    for x in a.others:
        name = x if x in HELD else Path(x).stem
        if name in a.runs:
            ap.error(f"{x} is given twice")
        a.runs[name] = (a.model, ["--drafter", x]) if x in HELD else (Path(x), [])
    a.runs[AGAIN] = (a.model, [])
    for p in (a.basalt, *(m for m, _ in a.runs.values())):
        if not p.is_file():
            ap.error(f"{p} is no file")
    return a


def main(argv=None) -> int:
    a = parse(sys.argv[1:] if argv is None else argv)
    if a.again:
        print(table(json.loads((a.again / "results.json").read_text(encoding="utf-8"))))
        return 0
    used = P.card_used_mib()
    if used is not None and used > P.USED_MIB:
        print(f"the card has {used} MiB in use: stop the running server first", file=sys.stderr)
        return 2
    a.out.mkdir(parents=True, exist_ok=True)
    out, t0 = a.out.resolve(), time.monotonic()
    results, failed = {}, []
    try:
        for name, (model, flags) in a.runs.items():     # every one from a new start: the experts on the card follow the replies
            print(f"\n=== {name} ({time.strftime('%H:%M:%S')}) {model.name} {' '.join(flags)}", flush=True)
            server = None
            try:
                server = P.Server([str(a.basalt.resolve()), "serve", str(model.resolve()), *P.BASE, "--host", "127.0.0.1",
                                   "--port", str(a.port), *a.extra, *P.setting("everyday"), *flags], a.port,
                                  out / f"server-{name}.log", a.start_timeout)
                results[name] = D.answer(server, a)
            except (OSError, RuntimeError, KeyError, ValueError) as e:
                print(f"  FAILED: {e}", flush=True)
                failed.append(name)
            finally:
                if server:
                    server.stop()
                    kept = out / f"engine-{name}.log"
                    server.keep_engine_log(kept)
                    if name in results:
                        log = kept.read_text(encoding="utf-8", errors="replace") if kept.is_file() else ""
                        results[name]["experts"] = experts_on_card(log + server.text())
                P.wait_card_free(P.USED_MIB, 60)
            (out / "results.json").write_text(json.dumps(results, ensure_ascii=False), encoding="utf-8")
    except KeyboardInterrupt:
        print("\nstopped; what was measured so far:")
    text = table(results) if results else "nothing was measured"
    if failed:
        text += f"\n\nfailed: {', '.join(failed)}"
    (out / "summary.txt").write_text(text + "\n", encoding="utf-8")
    print(f"\n=== summary ({(time.monotonic() - t0) / 60:.0f} minutes)\n{text}\n\nsummary: {out / 'summary.txt'}")
    return 1 if failed or not results else 0


if __name__ == "__main__":
    sys.exit(main())
