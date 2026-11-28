import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, f1_score

from src.evaluation.final_test import (arm_scores, bootstrap_weights, confusion, load_test_inputs, paired,
                                       scores_from_confusion, test_drop)


class TestFinalTestHelpers(unittest.TestCase):
    def test_fast_scores_match_sklearn_including_absent_classes(self):
        rng = np.random.default_rng(0)
        for trial in range(20):
            y = rng.integers(0, 7 if trial % 2 else 5, 300)  # some trials lack classes 5 and 6 in y
            pred = rng.integers(0, 7, 300)
            s = scores_from_confusion(confusion(np.ones(300), y, pred))
            self.assertAlmostEqual(float(s["balanced_accuracy"]), balanced_accuracy_score(y, pred), places=12)
            self.assertAlmostEqual(float(s["macro_f1"]),
                                   f1_score(y, pred, labels=np.arange(7), average="macro", zero_division=0), places=12)

    def test_weights_equal_explicit_lesion_resampling(self):
        rng = np.random.default_rng(1)
        groups = np.repeat(np.arange(40), 2)
        y, pred = rng.integers(0, 7, 80), rng.integers(0, 7, 80)
        w = bootstrap_weights(groups, n_boot=3, seed=5)
        _, gi = np.unique(groups, return_inverse=True)
        draws = np.random.default_rng(5)
        for b in range(3):
            picks = draws.integers(0, 40, 40)
            idx = np.concatenate([np.flatnonzero(gi == g) for g in picks])
            expected = balanced_accuracy_score(y[idx], pred[idx])
            got = scores_from_confusion(confusion(w[b], y, pred))["balanced_accuracy"]
            self.assertAlmostEqual(float(got), expected, places=12)

    def test_paired_p_formula(self):
        r = paired(0.7, 0.6, np.full(9, 0.1), np.zeros(9))  # every resample favours a
        self.assertAlmostEqual(r["p_value"], 2 * 1 / 10)  # 2 * (1 + 0) / (9 + 1)
        r = paired(0.6, 0.6, np.zeros(9), np.zeros(9))  # all ties
        self.assertEqual(r["p_value"], 1.0)

    def test_test_masks(self):
        self.assertTrue(test_drop(10, 1.0, 3).all())
        self.assertFalse(test_drop(10, 0.0, 3).any())
        np.testing.assert_array_equal(test_drop(1000, 0.5, 2), test_drop(1000, 0.5, 2))
        self.assertFalse(np.array_equal(test_drop(1000, 0.5, 2), test_drop(1000, 0.5, 3)))

    def test_label_free_loader_never_returns_dx(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            (tmp / "image_features").mkdir()
            pd.DataFrame({"image_id": ["b", "a"], "lesion_id": ["L2", "L1"], "dx": ["SENTINEL", "SENTINEL"],
                          "age": [40.0, 50.0], "sex": ["male", "female"], "localization": ["back", "face"]}
                         ).to_csv(tmp / "test.csv", index=False)
            np.save(tmp / "image_features" / "x_test_embeddings.npy", np.array([[1.0], [2.0]], dtype=np.float32))
            pd.DataFrame({"row_index": [0, 1], "image_id": ["a", "b"], "dx": ["SENTINEL", "SENTINEL"]}
                         ).to_csv(tmp / "image_features" / "x_test_index.csv", index=False)
            meta, x = load_test_inputs(tmp, "x")
        self.assertNotIn("dx", meta.columns)
        self.assertEqual(meta["image_id"].tolist(), ["b", "a"])
        self.assertEqual(x[:, 0].tolist(), [2.0, 1.0])  # reordered to test.csv order by image_id

    def test_arm_scores_shapes(self):
        y = np.arange(7).repeat(5)
        proba = np.eye(7)[y]
        s = arm_scores(proba, y, bootstrap_weights(np.arange(35), n_boot=10, seed=1))
        self.assertEqual(float(s["point"]["balanced_accuracy"]), 1.0)
        self.assertEqual(s["boot"]["macro_f1"].shape, (10,))


if __name__ == "__main__":
    unittest.main()
