import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler

from src.models.ensemble import Ensemble, save_ensemble, scaler_from_dict, scaler_to_dict
from src.models.fusion import FusionNet
from src.preprocessing.clinical_preprocessor import ClinicalPreprocessor
from src.training.trainer import predict_proba

META = pd.DataFrame({"age": [30.0, 45.0, np.nan, 60.0, 0.0, 75.0],
                     "sex": ["male", "female", "unknown", "male", "female", "male"],
                     "localization": ["back", "face", "trunk", "unknown", "back", "face"]})


def build():
    rng = np.random.default_rng(0)
    folds, members, backgrounds = {}, {}, {}
    for k in (0, 1):
        x = rng.normal(size=(6, 4)).astype(np.float32)
        scaler, clinical = StandardScaler().fit(x), ClinicalPreprocessor().fit(META)
        names = clinical.get_feature_names_out()
        folds[k] = {"scaler": scaler, "clinical": clinical, "age_fill": float(k)}
        torch.manual_seed(k)
        members[(k, 0)] = FusionNet(names, "attention", d=8, heads=2, img_dim=4, age_fill=float(k)).eval()
        backgrounds[k] = {"image_id": np.array(["a", "b"]), "x_img": x[:2], "x_clin": clinical.transform(META).to_numpy(np.float32)[:2]}
    config = {"mode": "attention", "reliability_mask": False, "mask_p": 0.0, "clinical_off": False, "d": 8, "heads": 2,
              "img_dim": 4, "clin_names": names, "classes": list("abcdefg")}
    return config, folds, members, backgrounds


class TestEnsemble(unittest.TestCase):
    def test_scaler_round_trip_is_exact(self):
        s = StandardScaler().fit(np.random.default_rng(1).normal(size=(20, 3)))
        x = np.random.default_rng(2).normal(size=(5, 3)).astype(np.float32)
        np.testing.assert_array_equal(scaler_from_dict(scaler_to_dict(s)).transform(x), s.transform(x))

    def test_saved_ensemble_reproduces_members_and_detects_tampering(self):
        config, folds, members, backgrounds = build()
        raw_x = np.random.default_rng(3).normal(size=(6, 4)).astype(np.float32)
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "ens"
            save_ensemble(out, config, folds, members, backgrounds, {"note": "test"})
            with self.assertRaises(FileExistsError):
                save_ensemble(out, config, folds, members, backgrounds, {})
            ens = Ensemble(out)
            expected = []
            for (k, s), m in members.items():
                xi = folds[k]["scaler"].transform(raw_x).astype(np.float32)
                xc = folds[k]["clinical"].transform(META).to_numpy(np.float32)
                p = predict_proba(m, (xi, xc))
                np.testing.assert_array_equal(predict_proba(ens.members[(k, s)], ens.member_inputs(k, raw_x, META)), p)
                expected.append(p)
            np.testing.assert_array_equal(ens.predict_proba(raw_x, META), np.mean(expected, axis=0))
            np.testing.assert_array_equal(ens.backgrounds[1]["x_img"], backgrounds[1]["x_img"])
            (out / "scaler_fold0.json").write_text("{}", encoding="utf-8")
            with self.assertRaises(ValueError):
                Ensemble(out)


if __name__ == "__main__":
    unittest.main()
