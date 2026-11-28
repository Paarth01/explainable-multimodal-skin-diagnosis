import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from src.preprocessing import ClinicalPreprocessor


class TestClinicalPreprocessor(unittest.TestCase):
    def setUp(self):
        self.train = pd.DataFrame({
            "age": [20, 40, None, 0],
            "sex": ["male", "female", "unknown", "male"],
            "localization": ["back", "face", "unknown", "back"],
        })

    def test_fit_transform_shape_and_numeric_output(self):
        prep = ClinicalPreprocessor()
        output = prep.fit_transform(self.train)
        self.assertEqual(len(output), len(self.train))
        self.assertEqual(list(output.columns), prep.get_feature_names_out())
        self.assertTrue(all(np.issubdtype(t, np.number)
                            for t in output.dtypes))

    def test_age_missingness_and_zero_are_distinguished(self):
        prep = ClinicalPreprocessor().fit(self.train)
        output = prep.transform(self.train)
        # Row 2 has missing age; row 3 has a genuine age of zero.
        self.assertEqual(output.iloc[2]["age_reliable"], 0.0)
        self.assertEqual(output.iloc[3]["age_reliable"], 1.0)
        self.assertTrue(np.isfinite(output["age_scaled"]).all())

    def test_missing_unknown_and_unseen_categories_are_distinct(self):
        prep = ClinicalPreprocessor().fit(self.train)
        sample = pd.DataFrame({
            "age": [30, 30, 30],
            "sex": ["unknown", None, "nonbinary_new_value"],
            "localization": ["back", "back", "new_location"],
        })
        output = prep.transform(sample)

        self.assertEqual(
            output.iloc[0]["sex___UNKNOWN_"], 1.0
        )
        self.assertEqual(
            output.iloc[1]["sex___MISSING_"], 1.0
        )
        self.assertEqual(
            output.iloc[2]["sex___UNSEEN_"], 1.0
        )
        self.assertEqual(output["sex_reliable"].tolist(), [0.0, 0.0, 0.0])
        self.assertEqual(
            output["localization_reliable"].tolist(), [1.0, 1.0, 0.0]
        )

    def test_unseen_categories_do_not_change_feature_schema(self):
        prep = ClinicalPreprocessor().fit(self.train)
        before = prep.get_feature_names_out()
        prep.transform(pd.DataFrame({
            "age": [33],
            "sex": ["brand_new"],
            "localization": ["brand_new_location"],
        }))
        self.assertEqual(before, prep.get_feature_names_out())

    def test_save_load_round_trip(self):
        prep = ClinicalPreprocessor().fit(self.train)
        expected = prep.transform(self.train)

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "preprocessor.json"
            prep.save(path)
            loaded = ClinicalPreprocessor.load(path)
            actual = loaded.transform(self.train)

        pd.testing.assert_frame_equal(expected, actual)

    def test_fit_rejects_all_missing_age(self):
        frame = self.train.copy()
        frame["age"] = [None, np.nan, None, np.nan]
        with self.assertRaisesRegex(ValueError, "no observed finite values"):
            ClinicalPreprocessor().fit(frame)

    def test_transform_before_fit_fails(self):
        with self.assertRaisesRegex(RuntimeError, "not fitted"):
            ClinicalPreprocessor().transform(self.train)

    def test_fit_requires_columns(self):
        with self.assertRaisesRegex(ValueError, "Missing required columns"):
            ClinicalPreprocessor().fit(pd.DataFrame({"age": [20]}))


if __name__ == "__main__":
    unittest.main(verbosity=2)
