"""P9 study logic: selection rule, tau adjustment, melanoma operating point, feature loading, npz predictions."""
import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

from src.baselines.image_baseline import CLASSES
from src.data.p9_features import load_feature_matrix
from src.training.cv import run_cv
from src.training.p9 import (CANDIDATES, adjust, candidate_name, mel_sensitivity_at_specificity, select_per_fold,
                             select_pooled, tau_table)


def fake_results(score):
    """score(candidate, seed, fold) -> inner score; both inner metrics are set to it."""
    out = {}
    for f, r in CANDIDATES:
        name = candidate_name(f, r)
        out[name] = {"runs": [{"seed": s, "fold": k, "selection": {"inner_metrics": {
            "balanced_accuracy": score(name, s, k), "macro_f1": score(name, s, k)}}} for s in (0, 1, 2) for k in range(5)]}
    return out


class TestSelection(unittest.TestCase):
    def test_seed_average_and_ties(self):
        def score(name, s, k):
            if name == "F3_R2":
                return 0.9 if s == 0 else 0.5   # best in one seed only: mean 0.633
            if name == "F2_R1":
                return 0.70                      # best on average
            if name == "F5_R4":
                return 0.70                      # tied with F2_R1 but later in the order
            return 0.60
        chosen = select_per_fold(fake_results(score), list(range(5)))
        self.assertEqual({c for c, _ in chosen.values()}, {"F2_R1"})
        best, scores = select_pooled(fake_results(score), list(range(5)))
        self.assertEqual(best, "F2_R1")
        self.assertAlmostEqual(scores["F3_R2"], (0.9 + 0.5 + 0.5) / 3)

    def test_all_equal_picks_the_p3_configuration(self):
        chosen = select_per_fold(fake_results(lambda n, s, k: 0.5), list(range(5)))
        self.assertTrue(all(c == "F0_R1" for c, _ in chosen.values()))


class TestTau(unittest.TestCase):
    def test_adjust(self):
        rng = np.random.default_rng(0)
        p = rng.dirichlet(np.ones(7), size=20)
        prior = np.array([0.03, 0.05, 0.11, 0.01, 0.11, 0.67, 0.02])
        np.testing.assert_allclose(adjust(p, prior, 0.0), p, atol=1e-12)
        q = p * prior
        np.testing.assert_allclose(adjust(p, prior, -1.0), q / q.sum(1, keepdims=True), atol=1e-12)

    def test_tau_table_and_mel_operating_point(self):
        y = np.repeat(np.arange(7), 5)
        p = np.full((35, 7), 0.01)
        p[np.arange(35), y] = 0.94
        table = tau_table([(y, p, np.full(7, 1 / 7))])
        self.assertAlmostEqual(table["0.0"]["balanced_accuracy"], 1.0)
        self.assertEqual(len(table), 7)
        self.assertEqual(mel_sensitivity_at_specificity(y, p), 1.0)


def write_set(d: Path, unit: str, view: str, partition: str, ids: list, x: np.ndarray):
    stem = f"dinov2mv_{unit}_{view}_{partition}"
    np.save(d / f"{stem}_features.npy", x)
    pd.DataFrame({"row_index": np.arange(len(ids)), "image_id": ids}).to_csv(d / f"{stem}_index.csv", index=False)
    sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
    (d / f"{stem}_manifest.json").write_text(json.dumps({"features_sha256": sha(d / f"{stem}_features.npy"),
                                                          "index_sha256": sha(d / f"{stem}_index.csv")}))


class TestFeatureLoading(unittest.TestCase):
    def test_alignment_columns_and_hashes(self):
        with tempfile.TemporaryDirectory() as t:
            d = Path(t)
            xt = np.arange(3 * 1536, dtype=np.float32).reshape(3, 1536)
            xv = -np.arange(2 * 1536, dtype=np.float32).reshape(2, 1536)
            write_set(d, "s518c518", "orig", "train", ["a", "b", "c"], xt)
            write_set(d, "s518c518", "orig", "validation", ["d", "e"], xv)
            with self.assertRaises(ValueError):  # the files must cover exactly the requested IDs
                load_feature_matrix("F5", np.array(["e", "a", "c"]), d)
            x, prov = load_feature_matrix("F5", np.array(["e", "a", "c", "b", "d"]), d)
            x = x[:3]
            np.testing.assert_array_equal(x, np.stack([xv[1], xt[0], xt[2]]))
            x4, _ = load_feature_matrix("F4", np.array(["b", "a", "c", "d", "e"]), d)
            np.testing.assert_array_equal(x4[:1], xt[[1], :768])
            self.assertIn("manifest_sha256", prov["files"]["train"])
            np.save(d / "dinov2mv_s518c518_orig_train_features.npy", xt + 1)  # tampered file
            with self.assertRaises(ValueError):
                load_feature_matrix("F5", np.array(["a", "b", "c", "d", "e"]), d)


class TestRunCvNpz(unittest.TestCase):
    def test_npz_predictions(self):
        rng = np.random.default_rng(1)
        y = np.tile(np.arange(7), 3)
        class Part(SimpleNamespace):
            def __len__(self):
                return len(self.y)
        outer = Part(image_id=np.array([f"I{i}" for i in range(21)]), lesion_id=np.array([f"L{i}" for i in range(21)]), y=y)
        fd = SimpleNamespace(k=0, inner_k=1, train=list(range(30)), inner=list(range(10)), outer=outer)
        proba = rng.dirichlet(np.ones(7), size=21)
        with tempfile.TemporaryDirectory() as t:
            res = run_cv("stub", lambda f, s: (proba, {"x": 1}), [fd], [0], Path(t), {}, predictions_format="npz")
            with np.load(Path(t) / "stub" / "predictions.npz", allow_pickle=False) as z:
                np.testing.assert_array_equal(z["proba"], proba.astype(np.float32))
                self.assertEqual(list(z["image_id"]), list(outer.image_id))
                self.assertEqual(z["image_id"].dtype.kind, "U")
            self.assertFalse((Path(t) / "stub" / "predictions.csv").exists())
            self.assertIn("balanced_accuracy", res["runs"][0]["metrics"])


if __name__ == "__main__":
    unittest.main()
