import unittest

import numpy as np

from src.evaluation.metrics import (N_CLASSES, SCALAR_METRICS, check_proba, corrected_resampled_ttest,
                                    evaluate, expected_calibration_error, grouped_bootstrap_ci, holm_adjust)


def peaked(labels, p=1.0):
    """Probability rows with mass p on the given class and the rest spread evenly."""
    labels = np.asarray(labels)
    out = np.full((len(labels), N_CLASSES), (1 - p) / (N_CLASSES - 1))
    out[np.arange(len(labels)), labels] = p
    return out


class TestMetrics(unittest.TestCase):
    def test_perfect_predictions(self):
        y = np.arange(N_CLASSES).repeat(3)
        m = evaluate(y, peaked(y))
        self.assertEqual(m["accuracy"], 1.0)
        self.assertEqual(m["macro_auroc"], 1.0)
        self.assertAlmostEqual(m["ece"], 0.0)
        self.assertAlmostEqual(m["brier"], 0.0)

    def test_ece_hand_computed(self):
        # Four predictions at confidence 0.9, three correct: |0.75 - 0.9| = 0.15
        y = np.array([0, 1, 2, 3])
        self.assertAlmostEqual(expected_calibration_error(y, peaked([0, 1, 2, 4], 0.9)), 0.15)

    def test_float32_drift_is_renormalised(self):
        y = np.arange(N_CLASSES)
        drifted = peaked(y, 0.9) * (1 + 5e-7)  # like float32 predict_proba rows
        _, p = check_proba(y, drifted)
        np.testing.assert_allclose(p.sum(axis=1), 1.0, rtol=0, atol=1e-15)

    def test_invalid_probabilities_rejected(self):
        y = np.array([0, 1])
        with self.assertRaises(ValueError):
            check_proba(y, np.ones((2, N_CLASSES)))
        with self.assertRaises(ValueError):
            check_proba(y, peaked(y)[:, :3])

    def test_bootstrap_resamples_whole_groups(self):
        rng = np.random.default_rng(1)
        y = rng.integers(0, N_CLASSES, 40).repeat(2)  # 40 groups, two identical rows each
        proba = rng.dirichlet(np.ones(N_CLASSES), 40).repeat(2, axis=0)
        groups = np.arange(40).repeat(2)

        def accuracy_with_pairs_intact(yb, pb):
            _, counts = np.unique(pb, axis=0, return_counts=True)
            self.assertTrue((counts % 2 == 0).all(), "a group was split during resampling")
            return SCALAR_METRICS["accuracy"](yb, pb)

        ci = grouped_bootstrap_ci(y, proba, groups, accuracy_with_pairs_intact, n_boot=200, seed=3)
        self.assertEqual(ci["n_groups"], 40)
        self.assertLessEqual(ci["ci_low"], ci["estimate"])
        self.assertLessEqual(ci["estimate"], ci["ci_high"])
        again = grouped_bootstrap_ci(y, proba, groups, SCALAR_METRICS["accuracy"], n_boot=200, seed=3)
        self.assertEqual((ci["ci_low"], ci["ci_high"]), (again["ci_low"], again["ci_high"]))

    def test_corrected_ttest_zero_variance(self):
        self.assertEqual(corrected_resampled_ttest([0.02] * 5, n_train=4, n_test=1)["p_value"], 0.0)
        self.assertEqual(corrected_resampled_ttest([0.0] * 5, n_train=4, n_test=1)["p_value"], 1.0)

    def test_holm_hand_computed(self):
        # sorted: 0.01*3=0.03, 0.03*2=0.06, 0.04*1=0.04 -> monotone 0.06
        np.testing.assert_allclose(holm_adjust([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06])

    def test_corrected_ttest_hand_computed(self):
        # mean 2.5, sample variance 5/3, correction (1/4 + 1/4)
        r = corrected_resampled_ttest([1, 2, 3, 4], n_train=4, n_test=1)
        self.assertAlmostEqual(r["t"], 2.5 / np.sqrt(0.5 * 5 / 3))
        self.assertEqual(r["df"], 3)
        self.assertTrue(0.05 < r["p_value"] < 0.10)
        half = 3.182446305284263 * np.sqrt(0.5 * 5 / 3)  # t(0.975, df=3) x corrected SE
        self.assertAlmostEqual(r["ci95_low"], 2.5 - half)
        self.assertAlmostEqual(r["ci95_high"], 2.5 + half)
        plain_paired_t = 2.5 / np.sqrt((5 / 3) / 4)
        self.assertLess(r["t"], plain_paired_t)  # the correction is more conservative


if __name__ == "__main__":
    unittest.main()
