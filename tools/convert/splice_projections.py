#!/usr/bin/env python3
"""A published qwen4exp pack with the dense projections and the output head of a fine-tune that changed only those.

  python3 tools/convert/splice_projections.py --splice PACK --checkpoint DIR --dry-run
  python3 tools/convert/splice_projections.py --splice PACK --checkpoint DIR --out NEW [--expect N]

PACK is a --one-copy pack (its projections only in `dense_i8`, its head only in `head_i8`). DIR holds the fine-tune's
config.json, model.safetensors.index.json and the BF16 shards with the tensors it changed; the others are not needed. Every int8 projection and
the head found in DIR is rounded as the pack's own were and takes the old rows' place, so every section keeps its place
and size, and the experts, the n-gram table, the drafters and the rest are copied byte for byte.

A pack that would mix two models is refused: a hyper-connection matrix or a small dense tensor DIR holds must be the
pack's bytes. DIR's routed experts are not compared (the pack's are rounded with calibration data): the tool names their
layers. --dry-run compares and writes nothing.

PACK is only read. NEW is written beside its final name as a hidden .partial file, read back (every section against its
hash, and every byte outside the changed tensors against PACK) and only then given its name, so an interrupted run
leaves no NEW. It needs PACK's size in free space."""
from __future__ import annotations

import argparse
import json
import multiprocessing
import os
import re
import shutil
import signal
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import checkpoint as C  # noqa: E402
import checkpoint_tensors as T  # noqa: E402
import model_sections as S  # noqa: E402
from convert_job import Job, die, source_record  # noqa: E402
from model_file import ModelFile  # noqa: E402

LM = "model.language_model."


def same_bytes(pack: Path, off: int, want: bytes) -> bool:
    with open(pack, "rb") as f:
        f.seek(off)
        return f.read(len(want)) == want


def int8_rows(dense, name, rec, where, pool):
    """`name`'s new bytes as the pack lays them out: (codes, scales)."""
    codes, scales = [], []
    for b in C.bounded_imap(pool, T._i8_job, dense.jobs(rec["in"], rec["out"], where), 64):
        if isinstance(b, str):
            die(f"{name}: {b}")
        codes.append(b[0])
        scales.append(b[1])
    return b"".join(codes), b"".join(s.tobytes() for s in scales)


def frozen(pack: Path, base: ModelFile, meta: dict, ck, dense) -> tuple[int, list[str]]:
    """How many of DIR's other tensors were compared with the pack's, and the names of those that differ."""
    bad, n = [], 0
    fp8 = meta["hc_fp8"]["tensors"]
    at = base.section("hc_fp8")[0]
    for name, t in dense.tensors.items():
        if name in fp8:
            r = fp8[name]
            q, sc = C.fp8_row_quantize(dense.values(name))
            ok = same_bytes(pack, at + r["codes"], q.tobytes()) and same_bytes(pack, at + r["scales"], sc.astype("<u2").tobytes())
            n += 1
            bad += [] if ok else [name]
    pool_at = base.section("dense")[0]
    for line in base.read("dense.index").decode("utf-8").splitlines():
        r = line.split()
        if line.startswith("#") or not r or int(r[4]) <= 0 or r[0] not in dense.tensors:
            continue
        if dense.tensors[r[0]].type_name not in ("F32", "F16", "BF16"):
            continue
        want = dense.bytes(r[0]).tobytes()
        n += 1
        if len(want) != int(r[4]) or not same_bytes(pack, pool_at + int(r[3]), want):
            bad.append(r[0])
    return n, bad


def check_index(d: Path, ck):
    """DIR's shards hold every tensor its index puts in them."""
    path = d / "model.safetensors.index.json"
    if not path.is_file():
        die(f"{path} not found: it names each tensor's shard, and the shards are checked against it")
    where = json.loads(path.read_text(encoding="utf-8"))["weight_map"]
    have = {p.name for p in ck.shards}
    lost = sorted(k for k, f in where.items() if f in have and (k not in ck.t or ck.t[k][0].name != f))
    extra = sorted(k for k, (p, *_) in ck.t.items() if p.name in have and where.get(k) != p.name)
    if lost or extra:
        die(f"{d}: the shards are not the index's: " + ", ".join((lost + extra)[:8]))


def read_back(src: Path, base: ModelFile, new: Path, changed_ranges: dict[str, list[tuple[int, int]]]):
    """Reads `new` from the disk: every section against its hash, and what `changed_ranges` leaves out against `src`."""
    w = ModelFile(str(new), one_file=True)
    if w.names() != base.names():
        die("read back: the sections are not the pack's")
    for name in w.names():
        if not w.verify(name):
            die(f"read back: section {name} is not what was written")
        if name == "meta":
            continue
        if name not in changed_ranges:
            if w.sections[name][2] != base.sections[name][2]:
                die(f"read back: section {name} is not the pack's")
            continue
        (a, size), (b, _) = base.section(name), w.section(name)
        at = 0
        with open(src, "rb") as f, open(new, "rb") as g:
            for lo, hi in [*sorted(changed_ranges[name]), (size, size)]:
                f.seek(a + at)
                g.seek(b + at)
                while at < lo:
                    n = min(1 << 24, lo - at)
                    if f.read(n) != g.read(n):
                        die(f"read back: section {name} differs from the pack's outside the changed tensors")
                    at += n
                at = hi


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--splice", required=True, metavar="PACK", type=Path)
    ap.add_argument("--checkpoint", required=True, metavar="DIR", type=Path)
    ap.add_argument("--out", metavar="NEW", type=Path)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--expect", type=int, metavar="N", help="stop before writing unless exactly N tensors change")
    ap.add_argument("--force", action="store_true", help="overwrite NEW")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    a = ap.parse_args(argv)
    src = a.splice
    if not src.is_file():
        die(f"missing input: {src}")
    if not a.dry_run and a.out is None:
        ap.error("--out NEW, or --dry-run")
    if a.out is not None and a.out.exists() and not a.force:
        die(f"{a.out} exists (use --force to overwrite)")
    if a.out is not None and a.out.exists() and a.out.samefile(src):
        die("--out is the pack itself")
    if a.out is not None:
        room = shutil.disk_usage(a.out.resolve().parent)
        if room.free < src.stat().st_size + (1 << 30):
            die(f"{a.out.resolve().parent} has {room.free / (1 << 30):.1f} GiB free; the new pack takes "
                f"{src.stat().st_size / (1 << 30):.1f} GiB")
        for left in sorted(a.out.resolve().parent.glob(f".{a.out.name}.*.partial")):
            print(f"left by a run that was cut off (delete it when no other run writes it): {left}", flush=True)
    base = ModelFile(str(src), one_file=True)
    meta = json.loads(base.read("meta"))
    if (meta.get("gguf_kv") or {}).get("general.architecture") != "qwen4exp":
        die(f"{src} is no qwen4exp pack")
    di8, head, fp8 = meta.get("dense_i8") or {}, meta.get("head_i8") or {}, meta.get("hc_fp8") or {}
    if not di8.get("only_copy") or not head or not fp8 or di8.get("block") != "row" \
            or any(n.startswith("mtp.") or n in fp8["tensors"] for n in di8["tensors"]):
        die(f"{src} is no --one-copy pack: a projection has more than one form, and only dense_i8 would change")
    try:
        ck = C.Checkpoint(a.checkpoint)
        cd = C.CheckpointDense(ck, True, require_complete=False)
        rows = C.DenseInt8(cd, di8["scale"])
    except S.ConvertError as e:
        die(str(e))
    check_index(a.checkpoint, ck)
    plan = []
    for name, k, n, where in rows.plan:
        if name in fp8["tensors"] or name.startswith("mtp."):
            continue
        rec = di8["tensors"].get(name)
        if rec is None or (rec["in"], rec["out"]) != (k, n):
            die(f"{src}: {name} is not the checkpoint's [{n}, {k}]")
        plan.append((name, rec, where))
    if not plan and "lm_head.weight" not in ck.t:
        die(f"{a.checkpoint}: no projection and no output head")

    print(f"{a.checkpoint}: {len(plan)} projections{' and the output head' if 'lm_head.weight' in ck.t else ''}", flush=True)
    n, bad = frozen(src, base, meta, ck, cd)
    if bad:
        die(f"{len(bad)} tensors that would stay are not the checkpoint's, so the pack would mix two models: " + ", ".join(bad[:8]))
    print(f"the same in both: {n} hyper-connection, router, norm and convolution tensors", flush=True)

    d_off, d_size = base.section("dense_i8")
    h_off, h_size = base.section("head_i8")
    edits, changed = [], []          # (offset in dense_i8, bytes)
    with multiprocessing.Pool(a.workers) as pool:
        for name, rec, where in plan:
            codes, scales = int8_rows(rows, name, rec, where, pool)
            if same_bytes(src, d_off + rec["offset"], codes) and same_bytes(src, d_off + rec["scales_offset"], scales):
                continue
            changed.append(name)
            edits += [(rec["offset"], codes), (rec["scales_offset"], scales)]
        new_head = None
        if "lm_head.weight" in ck.t:
            hd = C.HeadInt8(ck)
            if hd.total != h_size or (hd.k, hd.n) != (head["in"], head["out"]):
                die(f"{src}: its output head is not the checkpoint's shape")
            new_head = b"".join(hd.chunks(pool))
            if same_bytes(src, h_off, new_head):
                new_head = None
    if new_head is not None:
        changed.append("output.weight")
    print(f"changed: {len(changed)}: " + (", ".join(changed) or "none"), flush=True)
    layers = sorted({int(m.group(1)) for k in ck.t if (m := re.match(re.escape(LM) + r"layers\.(\d+)\.mlp\.experts\.", k))})
    if layers:
        print(f"not compared: the routed experts of layers {', '.join(map(str, layers))}", flush=True)
    if a.expect is not None and len(changed) != a.expect:
        die(f"{len(changed)} tensors change, not {a.expect}; nothing was written")
    if a.dry_run or not changed:
        print("nothing written")
        return 0

    sources = {r["path"]: r for r in meta.get("sources") or []}
    for p in sorted({ck.t[k][0] for k in ck.t}):
        if p.name in sources:
            sources[p.name].update(source_record(p))
    meta["projections_from"] = {"checkpoint": a.checkpoint.resolve().name, "tensors": changed}
    edits.sort(key=lambda e: e[0])
    moved = {"dense_i8": [(o, o + len(b)) for o, b in edits]} if edits else {}
    if new_head is not None:
        moved["head_i8"] = [(0, h_size)]
    signal.signal(signal.SIGTERM, lambda *_: sys.exit("convert: stopped; the unfinished file was removed"))
    partial, w = S.stage_pack(a.out)
    job, ok = Job(w), False
    try:
        print("writing sections:", flush=True)
        for name in base.names():
            if name == "meta":
                continue
            off, size = base.section(name)
            if name == "dense_i8" and edits:
                def patched():
                    at = 0
                    with open(src, "rb") as f:
                        for o, b in [*edits, (d_size, b"")]:
                            f.seek(d_off + at)
                            while at < o:
                                c = f.read(min(1 << 24, o - at))
                                if not c:
                                    die(f"{src}: short read of dense_i8")
                                at += len(c)
                                yield c
                            if b:
                                yield b
                                at += len(b)
                job.chunks(name, patched())
            elif name == "head_i8" and new_head is not None:
                job.bytes(name, new_head)
            else:
                job.file(name, src, off, size)
                if w.entries[-1][3] != base.sections[name][2]:
                    die(f"section {name}: the copy's SHA-256 differs from {src}'s")
            if w.entries[-1][2] != size:
                die(f"section {name} would not keep its size")
        job.bytes("meta", json.dumps(meta, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))
        w.close()
        print("reading it back:", flush=True)
        read_back(src, base, partial, moved)
        ok = True
    finally:
        if not ok:
            try:
                w.f.close()
            except OSError:
                pass
            partial.unlink(missing_ok=True)
    S.publish_pack(partial, a.out, a.force)
    print("read back: every section matches its hash, and everything but the changed tensors is the old pack's")
    print(f"done: {a.out}, {a.out.stat().st_size / (1 << 30):.3f} GiB")
    return 0


if __name__ == "__main__":
    sys.exit(main())
