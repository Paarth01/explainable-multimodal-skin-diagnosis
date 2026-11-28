import unittest

import numpy as np
from torch import nn

from src.data.dataset import DATA_DIR, load_dev, load_folds
from src.training.cv import compare, prepare_fold
from src.training.trainer import predict_proba, train_classifier


class TestTrainer(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(0)
        self.y = np.arange(7).repeat(20)
        self.x = (np.eye(7)[self.y] * 3 + rng.normal(size=(140, 7))).astype(np.float32)  # separable

    def fit(self, seed):
        model, info = train_classifier(lambda: nn.Linear(7, 7), (self.x,), self.y, (self.x,), self.y,
                                       epochs=40, batch_size=32, lr=0.05, patience=10, seed=seed)
        return predict_proba(model, (self.x,)), info

    def test_learns_and_is_deterministic(self):
        p1, info = self.fit(seed=1)
        p2, _ = self.fit(seed=1)
        np.testing.assert_array_equal(p1, p2)
        np.testing.assert_allclose(p1.sum(axis=1), 1.0, atol=1e-9)
        self.assertGreater((p1.argmax(1) == self.y).mean(), 0.8)
        self.assertEqual(info["best_select_macro_f1"], max(h["select_macro_f1"] for h in info["history"]))


def fake_results(name, score_by_fold, seeds=(0, 1, 2)):
    runs = [{"seed": s, "fold": f, "n_train": 4800, "n_outer": 1600, "metrics": {"balanced_accuracy": v}}
            for s in seeds for f, v in enumerate(score_by_fold)]
    return {"experiment": name, "environment": {"git_commit": "abc", "cv_folds_sha256": "same"}, "runs": runs}


class TestCompare(unittest.TestCase):
    def test_seed_repeats_on_one_partition_are_not_extra_pairs(self):
        a = fake_results("a", [0.62, 0.60, 0.66, 0.63, 0.61])
        b = fake_results("b", [0.60, 0.59, 0.62, 0.62, 0.60])
        r = compare(a, b, "balanced_accuracy")
        self.assertEqual(r["n_pairs"], 5)  # 5 folds, not 15 (seed, fold) runs
        self.assertEqual(r["df"], 4)
        np.testing.assert_allclose(r["fold_differences"], [0.02, 0.01, 0.04, 0.01, 0.01])
        self.assertEqual(r["mean_within_fold_seed_sd"], 0.0)

    def test_different_fold_files_rejected(self):
        a, b = fake_results("a", [0.6] * 5), fake_results("b", [0.6] * 5)
        a["environment"]["cv_folds_sha256"], b["environment"]["cv_folds_sha256"] = "x1", "x2"
        with self.assertRaisesRegex(ValueError, "different fold files"):
            compare(a, b, "balanced_accuracy")

    def test_mismatched_runs_rejected(self):
        a = fake_results("a", [0.6] * 5)
        b = fake_results("b", [0.6] * 5, seeds=(0, 1))
        with self.assertRaisesRegex(ValueError, "different"):
            compare(a, b, "balanced_accuracy")


@unittest.skipUnless((DATA_DIR / "cv_folds.csv").exists(), "project data not present")
class TestFoldPreparation(unittest.TestCase):
    def test_partitions_are_disjoint_and_preprocessing_is_train_only(self):
        dev = load_dev()
        folds = load_folds(dev)
        fd = prepare_fold(dev, folds, 4)
        self.assertEqual(fd.inner_k, 0)
        parts = (fd.train, fd.inner, fd.outer)
        self.assertEqual(sum(len(p) for p in parts), len(dev))
        for a in range(3):
            for b in range(a + 1, 3):
                self.assertFalse(set(parts[a].lesion_id) & set(parts[b].lesion_id))
        # Scaler fitted on the training folds only: centred there, not exactly centred elsewhere.
        self.assertLess(np.abs(fd.train.x_img.mean(axis=0)).max(), 1e-4)
        self.assertGreater(np.abs(fd.outer.x_img.mean(axis=0)).max(), 1e-3)
        self.assertEqual(fd.train.x_clin.shape[1], 26)


if __name__ == "__main__":
    unittest.main()
