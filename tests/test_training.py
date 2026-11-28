import unittest

import numpy as np
from torch import nn

from src.data.dataset import DATA_DIR, load_dev, load_folds
from src.training.cv import prepare_fold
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
