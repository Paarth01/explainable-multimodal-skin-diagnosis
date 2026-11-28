import tempfile
import unittest
from pathlib import Path

import pandas as pd
from PIL import Image

from src.preprocessing.image_preprocessor import (
    inspect_image,
    resolve_image_path,
    validate_split_frames,
)


class TestImagePreprocessor(unittest.TestCase):
    def test_resolve_image_without_extension(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "ISIC_1.jpg"
            Image.new("RGB", (32, 24)).save(path)
            self.assertEqual(resolve_image_path(tmp, "ISIC_1"), path)

    def test_inspect_valid_image(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "valid.jpg"
            Image.new("RGB", (40, 30)).save(path)
            self.assertEqual(inspect_image(path), (40, 30))

    def test_reject_missing_image(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(FileNotFoundError):
                resolve_image_path(tmp, "does_not_exist")

    def test_split_validation_accepts_disjoint_ids(self):
        frames = {
            "train": pd.DataFrame({"image_id": ["a"], "dx": ["nv"], "split": ["train"]}),
            "validation": pd.DataFrame({"image_id": ["b"], "dx": ["mel"], "split": ["validation"]}),
            "test": pd.DataFrame({"image_id": ["c"], "dx": ["bcc"], "split": ["test"]}),
        }
        validate_split_frames(frames)

    def test_split_validation_rejects_cross_partition_overlap(self):
        frames = {
            "train": pd.DataFrame({"image_id": ["a"], "dx": ["nv"], "split": ["train"]}),
            "validation": pd.DataFrame({"image_id": ["a"], "dx": ["nv"], "split": ["validation"]}),
            "test": pd.DataFrame({"image_id": ["c"], "dx": ["bcc"], "split": ["test"]}),
        }
        with self.assertRaises(ValueError):
            validate_split_frames(frames)

    def test_split_validation_rejects_wrong_split_tag(self):
        frames = {
            "train": pd.DataFrame({"image_id": ["a"], "dx": ["nv"], "split": ["test"]}),
            "validation": pd.DataFrame({"image_id": ["b"], "dx": ["mel"], "split": ["validation"]}),
            "test": pd.DataFrame({"image_id": ["c"], "dx": ["bcc"], "split": ["test"]}),
        }
        with self.assertRaises(ValueError):
            validate_split_frames(frames)


if __name__ == "__main__":
    unittest.main()
