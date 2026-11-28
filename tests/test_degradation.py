import unittest
from types import SimpleNamespace

import numpy as np
import pandas as pd

from src.evaluation.degradation import (STATES, UNSEEN_VALUE, conditions, degrade, draw_mask,
                                        evaluate_degraded)
from src.preprocessing import ClinicalPreprocessor

TRAIN = pd.DataFrame({"age": [30, 50, 70, 40], "sex": ["male", "female", "male", "unknown"],
                      "localization": ["back", "face", "trunk", "unknown"]})
EVAL = pd.DataFrame({"age": [25.0, 60.0, 45.0], "sex": ["male", "female", "male"],
                     "localization": ["back", "trunk", "face"]})


class TestDegradation(unittest.TestCase):
    def setUp(self):
        self.prep = ClinicalPreprocessor().fit(TRAIN)
        self.flags = ["age_reliable", "sex_reliable", "localization_reliable"]

    def encode(self, meta):
        return self.prep.transform(meta)

    def test_missing_equals_preprocessor_encoding_of_nan(self):
        degraded = self.encode(degrade(EVAL, np.ones((3, 3), bool), "missing"))
        nan_meta = pd.DataFrame({"age": [np.nan] * 3, "sex": [np.nan] * 3, "localization": [np.nan] * 3})
        pd.testing.assert_frame_equal(degraded, self.encode(nan_meta))

    def test_states_use_their_own_one_hot_column_and_clear_every_flag(self):
        for state, col in (("missing", "_MISSING_"), ("unknown", "_UNKNOWN_"), ("unseen", "_UNSEEN_")):
            x = self.encode(degrade(EVAL, np.ones((3, 3), bool), state))
            self.assertTrue((x[self.flags] == 0).all().all(), state)
            self.assertTrue((x[f"sex__{col}"] == 1).all() and (x[f"localization__{col}"] == 1).all(), state)

    def test_only_selected_groups_change(self):
        drop = np.array([[False, True, False]] * 3)  # sex only
        x, clean = self.encode(degrade(EVAL, drop, "unseen")), self.encode(EVAL)
        site_and_age = [c for c in clean.columns if not c.startswith("sex")]
        pd.testing.assert_frame_equal(x[site_and_age], clean[site_and_age])
        self.assertNotIn(UNSEEN_VALUE, set(TRAIN["sex"]) | set(TRAIN["localization"]))

    def test_masks_are_mcar_and_seeded(self):
        rng = lambda: np.random.default_rng([1, 2, 3])
        m = draw_mask(20000, (0.0, 0.5, 1.0), rng())
        self.assertFalse(m[:, 0].any())
        self.assertTrue(m[:, 2].all())
        self.assertAlmostEqual(m[:, 1].mean(), 0.5, delta=0.02)
        np.testing.assert_array_equal(m, draw_mask(20000, (0.0, 0.5, 1.0), rng()))

    def test_common_random_numbers_nest_rates_and_pair_states(self):
        from src.evaluation.degradation import mask_uniforms
        u = mask_uniforms(3, 1, 5000)
        m25, m50 = u < 0.25, u < 0.5
        self.assertTrue((m50 | ~m25).all())  # 25% mask is a subset of the 50% mask
        np.testing.assert_array_equal(u, mask_uniforms(3, 1, 5000))
        self.assertFalse(np.array_equal(u, mask_uniforms(3, 2, 5000)))  # draws differ
        self.assertFalse(np.array_equal(u, mask_uniforms(4, 1, 5000)))  # folds differ

    def test_condition_set(self):
        c = conditions()
        self.assertEqual(len(c), len(STATES) * 4 + 1 + 2 * len(STATES))
        self.assertEqual(c["joint100_unseen"], ("unseen", (1.0, 1.0, 1.0)))

    def test_evaluate_degraded_is_paired_and_counts_unavailability(self):
        y = np.array([0, 1, 2])
        fd = SimpleNamespace(k=0, clinical=self.prep, outer=SimpleNamespace(meta=EVAL, x_img=np.zeros((3, 4)), y=y))
        names = self.prep.get_feature_names_out()
        rel = [names.index(f) for f in self.flags]
        seen = []

        def predict(x_img, x_clin):
            seen.append(x_clin.copy())
            return np.eye(7)[[0, 1, 2]]  # always correct, independent of metadata

        out = evaluate_degraded(predict, fd, rel)
        self.assertEqual(out["joint100_missing"]["unavailable_fraction"], 1.0)
        self.assertEqual(out["joint25_unknown"]["draws"], 5)
        self.assertEqual(out["joint100_unknown"]["balanced_accuracy"], 1.0)
        first = list(seen)
        seen.clear()
        evaluate_degraded(predict, fd, rel)
        for a, b in zip(first, seen):
            np.testing.assert_array_equal(a, b)  # identical degraded inputs on every call


if __name__ == "__main__":
    unittest.main()
