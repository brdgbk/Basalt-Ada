"""splice_projections.py: a --one-copy pack takes a fine-tune's projections and head and then holds, section by section,
what the whole recipe builds from the fine-tune."""
import copy
import json
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import checkpoint as C  # noqa: E402
import model_sections as S  # noqa: E402
import splice_projections as P  # noqa: E402
from test_checkpoint_qwen4moe import FIXTURE, build, tokenizer_files  # noqa: E402
from test_checkpoint_qwen4moe_dense import ModelFile, bf16, needs_regex, write_safetensors  # noqa: E402

LM = "model.language_model.layers."
INDEX = "model.safetensors.index.json"
HERE = Path(__file__).resolve().parent


@needs_regex
class SpliceProjectionsTest(unittest.TestCase):
    def setUp(self):
        cfg = copy.deepcopy(FIXTURE["base"])
        cfg["config"].get("text_config", cfg["config"])["shared_expert_intermediate_size"] = 128   # whole int8 blocks
        FIXTURE["i8"] = cfg
        self.addCleanup(FIXTURE.pop, "i8")
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)

    def checkpoint(self, where, edit=()):
        """The tiny checkpoint in two shards; `edit` names tensors that take other values. Shard 2: the head and, of the
        layers from 2 on, the projections and every second other tensor, so layers are cut across the shards as the
        published ones are."""
        d = self.tmp / where / "ck"
        d.mkdir(parents=True)
        spec, _ = build(d, "i8")
        one = d / "model-00001-of-00001.safetensors"
        head, base = S.read_safetensors_header(one)
        raw = one.read_bytes()
        one.unlink()
        rng = np.random.default_rng(9)
        shards = ({}, {})
        for i, (k, v) in enumerate(sorted(head.items())):
            if k == "__metadata__":
                continue
            a, b = v["data_offsets"]
            data = raw[base + a:base + b]
            if k in edit:
                self.assertEqual(v["dtype"], "BF16", k)
                data = bf16((rng.integers(-64, 64, size=v["shape"]) / 64).astype(np.float32)).tobytes()
            late = k == "lm_head.weight" or (k.startswith(LM) and int(k[len(LM):].split(".")[0]) >= 2 and (
                i % 2 or k in edit or re.search(r"self_attn\.[qkvo]_proj|in_proj_z|out_proj", k)))
            shards[bool(late)][k] = (v["dtype"], tuple(v["shape"]), data)
        self.assertTrue(set(edit) <= set(shards[1]), set(edit) - set(shards[1]))
        for i, t in enumerate(shards):
            write_safetensors(d / f"model-0000{i + 1}-of-00002.safetensors", t)
        (d / INDEX).write_text(json.dumps({"weight_map": {
            k: f"model-0000{i + 1}-of-00002.safetensors" for i, t in enumerate(shards) for k in t}}))
        tokenizer_files(d, spec.vocab)
        return d

    def run_py(self, script, *args, ok=True):
        r = subprocess.run([sys.executable, str(HERE / script), *map(str, args), "--workers", "2"], capture_output=True, text=True)
        self.assertEqual(r.returncode == 0, ok, r.stderr + r.stdout)
        return r.stdout + r.stderr

    def recipe(self, d):
        p = {k: d.parent / f"{k}.basalt" for k in ("base", "i8", "head", "one")}
        self.run_py("convert.py", "--checkpoint", d, "--out", p["base"])
        self.run_py("convert.py", "--checkpoint", d, "--dense-i8", "only", "--splice", p["base"], "--out", p["i8"])
        self.run_py("convert.py", "--checkpoint", d, "--splice", p["i8"], "--head-i8", "--hc-fp8", "--out", p["head"])
        self.run_py("convert.py", "--one-copy", "--splice", p["head"], "--out", p["one"])
        return p

    def edits(self, d):
        """The kinds of tensors ja-clean changes: a GDN layer's z and output, a sparse layer's q, k, v and o, the head."""
        t = C.Checkpoint(d).t
        gdn = min(int(k[len(LM):].split(".")[0]) for k in t if k.endswith("linear_attn.in_proj_z.weight")
                  and int(k[len(LM):].split(".")[0]) >= 2)
        qsa = min(int(k[len(LM):].split(".")[0]) for k in t if k.endswith("self_attn.q_proj.weight")
                  and int(k[len(LM):].split(".")[0]) >= 2)
        return [f"{LM}{gdn}.linear_attn.{n}.weight" for n in ("in_proj_z", "out_proj")] + \
               [f"{LM}{qsa}.self_attn.{n}_proj.weight" for n in "qkvo"] + ["lm_head.weight"]

    def test_the_spliced_pack_holds_the_rebuilt_sections(self):
        a = self.checkpoint("a")
        edit = self.edits(a)
        b = self.checkpoint("b", edit)
        old, new = self.recipe(a), self.recipe(b)
        part = self.tmp / "part"
        part.mkdir()
        for f in ("config.json", INDEX, "model-00002-of-00002.safetensors"):
            (part / f).write_bytes((b / f).read_bytes())
        out = self.tmp / "out.basalt"
        text = self.run_py("splice_projections.py", "--splice", old["one"], "--checkpoint", part, "--dry-run")
        self.assertIn(f"changed: {len(edit)}:", text)
        self.assertIn("not 3; nothing was written", self.run_py("splice_projections.py", "--splice", old["one"], "--checkpoint", part,
                                                                "--out", out, "--expect", 3, ok=False))
        self.assertFalse(out.exists())
        before = old["one"].read_bytes()
        text = self.run_py("splice_projections.py", "--splice", old["one"], "--checkpoint", part, "--out", out, "--expect", len(edit))
        self.assertIn("read back: every section matches", text)
        self.assertEqual(old["one"].read_bytes(), before)
        self.assertEqual(list(self.tmp.glob(".*.partial")), [])
        o, n, w = (ModelFile(str(p)) for p in (old["one"], new["one"], out))
        self.assertEqual(w.names(), n.names())
        moved = set()
        for name in n.names():
            if name == "meta":
                continue
            self.assertEqual(w.read(name), n.read(name), name)
            self.assertTrue(w.verify(name))
            if n.sections[name][2] != o.sections[name][2]:
                moved.add(name)
        self.assertEqual(moved, {"dense_i8", "head_i8"})
        mw, mn = (json.loads(m.read("meta")) for m in (w, n))
        for k in ("dense_i8", "head_i8", "hc_fp8", "tensors"):
            self.assertEqual(mw[k], mn[k])
        self.assertEqual(len(mw["projections_from"]["tensors"]), len(edit))
        # the pack's own checkpoint changes nothing
        self.assertIn("changed: 0", self.run_py("splice_projections.py", "--splice", old["one"], "--checkpoint", a, "--dry-run"))

    def test_refusals(self):
        a = self.checkpoint("a")
        old = self.recipe(a)
        t = C.Checkpoint(a).t
        out = self.tmp / "out.basalt"
        for step in ("base", "i8", "head"):
            self.assertIn("--one-copy", self.run_py("splice_projections.py", "--splice", old[step], "--checkpoint", a, "--out", out, ok=False))
        for end in ("mlp.gate.weight", "attn_hyper_connection.input_mix_weight_down.weight"):   # it would stay the pack's
            k = min(k for k in t if k.endswith(end) and int(k[len(LM):].split(".")[0]) >= 2)
            c = self.checkpoint(end, [k])
            self.assertIn("mix two models", self.run_py("splice_projections.py", "--splice", old["one"], "--checkpoint", c, "--out", out, ok=False))
        c = self.checkpoint("shard")
        index = json.loads((c / INDEX).read_text())
        index["weight_map"]["model.language_model.layers.3.gone.weight"] = "model-00002-of-00002.safetensors"
        (c / INDEX).write_text(json.dumps(index))
        self.assertIn("not the index's", self.run_py("splice_projections.py", "--splice", old["one"], "--checkpoint", c, "--dry-run", ok=False))
        (c / INDEX).unlink()
        self.assertIn("not found", self.run_py("splice_projections.py", "--splice", old["one"], "--checkpoint", c, "--dry-run", ok=False))
        self.assertFalse(out.exists())

    def test_the_read_back_sees_a_byte_that_moved(self):
        a = self.checkpoint("a")
        one = self.recipe(a)["one"]
        base = ModelFile(str(one), one_file=True)
        off, _ = base.section("dense_i8")
        bad = self.tmp / "bad.basalt"
        shutil.copy(one, bad)
        P.read_back(one, base, bad, {})
        with open(bad, "r+b") as f:
            f.seek(off + 5)
            b = f.read(1)
            f.seek(off + 5)
            f.write(bytes([b[0] ^ 1]))
        with self.assertRaisesRegex(SystemExit, "dense_i8"):
            P.read_back(one, base, bad, {})
        ModelFile.verify, keep = (lambda *_: True), ModelFile.verify      # past the hash: the comparison itself
        self.addCleanup(setattr, ModelFile, "verify", keep)
        P.read_back(one, base, bad, {"dense_i8": [(0, 16)]})
        with self.assertRaisesRegex(SystemExit, "outside the changed"):
            P.read_back(one, base, bad, {"dense_i8": [(16, 32)]})


if __name__ == "__main__":
    unittest.main()
