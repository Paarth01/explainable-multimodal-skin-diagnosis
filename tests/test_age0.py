import importlib.util
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from src.data.dataset import Split
from src.preprocessing.clinical_preprocessor import ClinicalPreprocessor

SPEC = importlib.util.spec_from_file_location(
    "run_age0_sensitivity", Path(__file__).resolve().parents[1] / "scripts" / "run_age0_sensitivity.py")
run_age0 = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(run_age0)


def split(ages):
    n = len(ages)
    meta = pd.DataFrame({"age": ages, "sex": ["male", "female"] * (n // 2), "localization": ["back", "face"] * (n // 2)})
    return Split(image_id=np.array([f"i{k}" for k in range(n)]), lesion_id=np.array([f"l{k}" for k in range(n)]),
                 y=np.zeros(n, dtype=np.int64), x_img=np.zeros((n, 2), np.float32), x_clin=np.zeros((n, 1), np.float32),
                 clin_names=["c"], meta=meta)


class TestAgeZeroAsMissing(unittest.TestCase):
    def test_only_age_zero_becomes_missing_and_the_input_is_unchanged(self):
        s = split([0.0, 5.0, np.nan, 40.0])
        v = run_age0.age_zero_as_missing(s)
        np.testing.assert_array_equal(v.meta["age"].to_numpy(), [np.nan, 5.0, np.nan, 40.0])
        np.testing.assert_array_equal(s.meta["age"].to_numpy(), [0.0, 5.0, np.nan, 40.0])  # original not mutated
        self.assertIs(v.x_img, s.x_img)
        pd.testing.assert_frame_equal(v.meta.drop(columns="age"), s.meta.drop(columns="age"))

    def test_the_encoder_then_imputes_the_median_and_clears_the_flag(self):
        v = run_age0.age_zero_as_missing(split([0.0, 20.0, 40.0, 60.0]))
        enc = ClinicalPreprocessor().fit(v.meta)
        x = enc.transform(v.meta)
        np.testing.assert_array_equal(x["age_reliable"].to_numpy(), [0.0, 1.0, 1.0, 1.0])
        self.assertAlmostEqual(x["age_scaled"].iloc[0], x["age_scaled"].iloc[2])  # median of 20, 40, 60 = 40


class TestPredictionChanges(unittest.TestCase):
    def frame(self, p_nv):
        rows = []
        for seed in (0, 1):
            for iid, p in zip(("a", "b"), p_nv):
                probs = {f"p_{c}": 0.0 for c in run_age0.CLASSES}
                probs["p_nv"], probs["p_bkl"] = p, 1.0 - p
                rows.append({"seed": seed, "fold": 0, "image_id": iid, "y_true": "nv", **probs})
        return pd.DataFrame(rows)

    def test_counts_argmax_changes_separately_for_age_zero_images(self):
        out = run_age0.prediction_changes(self.frame([0.4, 0.9]), self.frame([0.6, 0.9]), {"a"})
        self.assertEqual(out["age_zero"]["n_predictions"], 2)
        self.assertEqual(out["age_zero"]["n_argmax_changed"], 2)
        self.assertAlmostEqual(out["age_zero"]["mean_abs_change_true_class_probability"], 0.2)
        self.assertEqual(out["other"]["n_argmax_changed"], 0)
        self.assertEqual((out["age_zero"]["accuracy_original"], out["age_zero"]["accuracy_variant"]), (1.0, 0.0))

    def test_refuses_mismatched_files(self):
        with self.assertRaises(ValueError):
            run_age0.prediction_changes(self.frame([0.4, 0.9]).iloc[:3], self.frame([0.6, 0.9]), {"a"})


if __name__ == "__main__":
    unittest.main()
