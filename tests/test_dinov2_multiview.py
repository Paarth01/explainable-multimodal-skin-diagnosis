"""P9 multi-view extractor: flips, file safety, resume, the reproduction gate and the view mean (stub featurizer)."""
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from src.feature_extraction.dinov2_multiview import (DIM, derive_view_mean, dev_image_list, extract_view,
                                                     output_paths, view_image)

ROOT = Path(__file__).resolve().parents[1]


def stub(images):
    """Deterministic fake features: 1,536 values from the mean colour and the top-left pixel."""
    out = []
    for im in images:
        a = np.asarray(im, dtype=np.float32)
        base = np.concatenate([a.mean((0, 1)), a[0, 0]])
        out.append(np.resize(base, DIM) + np.arange(DIM, dtype=np.float32) / DIM)
    return np.stack(out).astype(np.float32)


class Interrupt(Exception):
    pass


def setup(tmp: Path):
    imgs = tmp / "images"
    imgs.mkdir()
    rows = []
    for i in range(6):
        a = np.zeros((6, 8, 3), np.uint8)
        a[..., 0], a[0, 0] = 30 * i, (i, 2 * i, 3 * i)
        Image.fromarray(a).save(imgs / f"I{i}.png")
        rows.append({"image_id": f"I{i}", "image_file": f"I{i}.png", "partition": "train" if i < 4 else "validation"})
    return imgs, pd.DataFrame(rows)


class TestMultiview(unittest.TestCase):
    def test_flips(self):
        a = np.arange(2 * 3 * 3, dtype=np.uint8).reshape(2, 3, 3)
        im = Image.fromarray(a)
        np.testing.assert_array_equal(np.asarray(view_image(im, "hflip")), a[:, ::-1])
        np.testing.assert_array_equal(np.asarray(view_image(im, "vflip")), a[::-1])
        np.testing.assert_array_equal(np.asarray(view_image(im, "hvflip")), a[::-1, ::-1])
        np.testing.assert_array_equal(np.asarray(view_image(im, "orig")), a)

    def test_extract_resume_refuse_and_gate(self):
        with tempfile.TemporaryDirectory() as t:
            tmp = Path(t)
            imgs, rows = setup(tmp)
            out, prog = tmp / "out", tmp / "prog"
            # reference run in one go
            full = extract_view("s256c224", "orig", rows, imgs, tmp / "ref", tmp / "refprog", stub, {"s": 1}, batch_size=2)
            # interrupted run, then resumed: identical bytes
            calls = {"n": 0}

            def flaky(images):
                calls["n"] += 1
                if calls["n"] == 2:
                    raise Interrupt()
                return stub(images)
            with self.assertRaises(Interrupt):
                extract_view("s256c224", "orig", rows, imgs, out, prog, flaky, {"s": 1}, batch_size=2)
            self.assertFalse(output_paths(out, "s256c224", "orig", "train")["features"].exists())
            res = extract_view("s256c224", "orig", rows, imgs, out, prog, stub, {"s": 1}, batch_size=2)
            for part in ("train", "validation"):
                self.assertEqual(res[part]["features_sha256"], full[part]["features_sha256"])
            self.assertEqual(list(prog.iterdir()), [])  # progress files removed when finished
            # a second call skips; changed settings in a fresh progress are refused only when progress exists
            again = extract_view("s256c224", "orig", rows, imgs, out, prog, stub, {"s": 1}, batch_size=2)
            self.assertEqual(again["train"]["features_sha256"], res["train"]["features_sha256"])
            # an output file without a manifest is never overwritten
            stray = output_paths(out, "s256c224", "hflip", "train")["features"]
            stray.write_bytes(b"x")
            with self.assertRaises(ValueError):
                extract_view("s256c224", "hflip", rows, imgs, out, prog, stub, {"s": 1})
            # the gate: exact reference passes; a perturbed one stops before anything is finalised
            ref = {p: (np.load(output_paths(out, "s256c224", "orig", p)["features"])[:, :DIM // 2],
                       rows[rows.partition == p].image_id.tolist()) for p in ("train", "validation")}
            ok = extract_view("s256c224", "orig", rows, imgs, tmp / "g1", tmp / "gp1", stub, {"s": 1}, gate_reference=ref)
            self.assertEqual(ok["train"]["gate"]["max_abs_diff_cls"], 0.0)
            bad = {p: (r + 1e-3, i) for p, (r, i) in ref.items()}
            with self.assertRaises(RuntimeError):
                extract_view("s256c224", "orig", rows, imgs, tmp / "g2", tmp / "gp2", stub, {"s": 1}, gate_reference=bad)
            self.assertFalse(output_paths(tmp / "g2", "s256c224", "orig", "train")["features"].exists())

    def test_view_mean(self):
        with tempfile.TemporaryDirectory() as t:
            tmp = Path(t)
            imgs, rows = setup(tmp)
            out = tmp / "out"
            for v in ("orig", "hflip", "vflip", "hvflip"):
                extract_view("s256c224", v, rows, imgs, out, tmp / "p", stub, {"s": 1})
            derive_view_mean("s256c224", ("orig", "hflip", "vflip", "hvflip"), out, "mean4")
            for p in ("train", "validation"):
                arrs = [np.load(output_paths(out, "s256c224", v, p)["features"]).astype(np.float64)
                        for v in ("orig", "hflip", "vflip", "hvflip")]
                got = np.load(output_paths(out, "s256c224", "mean4", p)["features"])
                np.testing.assert_array_equal(got, np.mean(arrs, axis=0).astype(np.float32))
                m = json.loads(output_paths(out, "s256c224", "mean4", p)["manifest"].read_text())
                self.assertEqual(len(m["derived_from"]), 4)

    def test_development_image_list(self):
        rows = dev_image_list(ROOT / "data" / "processed" / "HAM10000")  # train + validation manifests only
        self.assertEqual(len(rows), 8005)
        self.assertEqual(set(rows.partition), {"train", "validation"})


if __name__ == "__main__":
    unittest.main()
