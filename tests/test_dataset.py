import json
import os
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from src.data.dataset import DATA_DIR, load_dev, load_folds, load_split, make_cv_folds

IDS = ["ISIC_a", "ISIC_b", "ISIC_c", "ISIC_d"]
DX = ["nv", "mel", "bcc", "nv"]
LESIONS = ["L1", "L2", "L3", "L1"]


def write_fake_data(root: Path, clinical_dx=DX, clinical_ids=IDS) -> None:
    """Tiny 'train' split whose embedding and clinical files are stored in a different row order."""
    pd.DataFrame({"image_id": IDS, "lesion_id": LESIONS, "dx": DX}).to_csv(root / "train.csv", index=False)

    feat = root / "image_features"
    feat.mkdir()
    stored = [2, 0, 3, 1]  # embedding file row r holds image IDS[stored[r]]
    emb = np.zeros((4, 768), dtype=np.float32)
    emb[:, 0] = [10 * (i + 1) for i in stored]  # value encodes the image: a=10, b=20, ...
    np.save(feat / "dinov2_train_embeddings.npy", emb)
    pd.DataFrame({"row_index": range(4), "image_id": [IDS[i] for i in stored],
                  "dx": [DX[i] for i in stored], "lesion_id": [LESIONS[i] for i in stored]}
                 ).to_csv(feat / "dinov2_train_index.csv", index=False)

    clin = root / "clinical_features"
    clin.mkdir()
    order = [3, 1, 0, 2]
    pd.DataFrame({"image_id": [clinical_ids[i] for i in order], "lesion_id": [LESIONS[i] for i in order],
                  "dx": [clinical_dx[i] for i in order], "f1": [float(i + 1) for i in order]}
                 ).to_csv(clin / "clinical_features_train.csv", index=False)
    (clin / "clinical_preprocessing_manifest.json").write_text(json.dumps({"feature_names": ["f1"]}))


class TestAlignment(unittest.TestCase):
    def test_reordered_sources_are_realigned_by_image_id(self):
        with tempfile.TemporaryDirectory() as tmp:
            write_fake_data(Path(tmp))
            s = load_split("train", tmp)
        self.assertEqual(s.image_id.tolist(), IDS)
        self.assertEqual(s.x_img[:, 0].tolist(), [10, 20, 30, 40])
        self.assertEqual(s.x_clin[:, 0].tolist(), [1, 2, 3, 4])
        self.assertEqual(s.y.tolist(), [5, 4, 1, 5])  # nv, mel, bcc, nv

    def test_label_disagreement_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            write_fake_data(Path(tmp), clinical_dx=["nv", "mel", "bcc", "mel"])
            with self.assertRaisesRegex(ValueError, "dx disagrees"):
                load_split("train", tmp)

    def test_missing_image_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            write_fake_data(Path(tmp), clinical_ids=["ISIC_a", "ISIC_b", "ISIC_c", "ISIC_x"])
            with self.assertRaisesRegex(ValueError, "image_id set differs"):
                load_split("train", tmp)


# Opt-in only: two of these tests load the spent test split (test.csv with its labels, test features, test clinical
# features); the third reads only development files and is gated with them (TestFoldPreparation in test_training.py
# covers the same fold checks by default). The test set was used in P5 and P10 and must not be read routinely
# (README, "Rules for anyone continuing this work").
@unittest.skipUnless(os.environ.get("ALLOW_TEST_SPLIT_READ") == "1" and (DATA_DIR / "train.csv").exists(),
                     "opt-in (two of these tests read the spent test split); set ALLOW_TEST_SPLIT_READ=1 to run")
class TestRealData(unittest.TestCase):
    def test_splits_load_with_expected_shapes(self):
        for name, n in (("train", 6400), ("validation", 1605), ("test", 2008)):
            s = load_split(name)
            self.assertEqual(len(s), n)
            self.assertEqual(s.x_img.shape, (n, 768))
            self.assertEqual(s.x_clin.shape, (n, 26))
            self.assertEqual(s.image_id.tolist(), pd.read_csv(DATA_DIR / f"{name}.csv")["image_id"].tolist())

    def test_fold_generation_is_lesion_grouped_and_test_free(self):
        dev = load_dev()
        folds = make_cv_folds(dev)  # check_folds inside raises on lesion leakage or a missing class
        self.assertEqual(len(folds), 8005)
        test_ids = set(pd.read_csv(DATA_DIR / "test.csv")["image_id"])
        self.assertFalse(test_ids & set(folds["image_id"]))

    @unittest.skipUnless((DATA_DIR / "cv_folds.csv").exists(), "cv_folds.csv not generated yet")
    def test_saved_folds_match_dev_pool(self):
        dev = load_dev()
        fold = load_folds(dev)
        self.assertEqual(len(fold), len(dev))
        self.assertEqual(sorted(set(fold.tolist())), [0, 1, 2, 3, 4])


if __name__ == "__main__":
    unittest.main()
