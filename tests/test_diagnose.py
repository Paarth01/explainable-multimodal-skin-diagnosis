import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler

from src.explain.diagnose import explain_case, groups_for, prepare_metadata
from src.models.ensemble import Ensemble, save_ensemble
from src.models.fusion import FusionNet
from src.preprocessing.clinical_preprocessor import ClinicalPreprocessor
from src.training.trainer import predict_proba

ROOT = Path(__file__).resolve().parents[1]

META = pd.DataFrame({"age": [30.0, 45.0, np.nan, 60.0, 0.0, 75.0],
                     "sex": ["male", "female", "unknown", "male", "female", "male"],
                     "localization": ["back", "face", "trunk", "unknown", "back", "face"]})


def tiny_ensemble(tmp: Path) -> Ensemble:
    rng = np.random.default_rng(0)
    folds, members, backgrounds = {}, {}, {}
    for k in (0, 1):
        x = rng.normal(size=(8, 4)).astype(np.float32)
        scaler, clinical = StandardScaler().fit(x), ClinicalPreprocessor().fit(META)
        names = clinical.get_feature_names_out()
        folds[k] = {"scaler": scaler, "clinical": clinical, "age_fill": 0.0}
        for s in (0, 1):
            torch.manual_seed(10 * k + s)
            members[(k, s)] = FusionNet(names, "attention", d=8, heads=2, img_dim=4).eval()
        backgrounds[k] = {"image_id": np.array([f"b{i}" for i in range(6)]),
                          "x_img": scaler.transform(x[:6]).astype(np.float32),
                          "x_clin": clinical.transform(META).to_numpy(np.float32)}
    config = {"mode": "attention", "reliability_mask": False, "mask_p": 0.0, "clinical_off": False, "d": 8, "heads": 2,
              "img_dim": 4, "clin_names": names, "classes": list("abcdefg")}
    save_ensemble(tmp / "ens", config, folds, members, backgrounds, {"environment": {"torch_threads": 1, "git_commit": "x"}})
    return Ensemble(tmp / "ens")


class TestMetadata(unittest.TestCase):
    def test_unknown_is_recoded_as_missing_unless_kept(self):
        m, notes = prepare_metadata("50", "Unknown", "unknown")
        self.assertIsNone(m["sex"].iloc[0])
        self.assertIsNone(m["localization"].iloc[0])
        self.assertEqual(len(notes), 2)
        m, _ = prepare_metadata("", "unknown", "back", keep_unknown=True)
        self.assertEqual(m["sex"].iloc[0], "unknown")
        self.assertTrue(np.isnan(m["age"].iloc[0]))

    def test_age_must_be_finite_and_non_negative_and_old_ages_are_noted(self):
        for bad in ("inf", "-inf", -5, 131, "1e40"):
            with self.assertRaises(ValueError):
                prepare_metadata(bad, "male", "back")
        _, notes = prepare_metadata(90, "male", "back")
        self.assertEqual(len(notes), 1)
        self.assertIn("age 90 is above 85", notes[0])
        self.assertIn("age 85.000001 is", prepare_metadata("85.000001", "male", "back")[1][0])
        self.assertEqual(prepare_metadata(85, "male", "back")[1], [])


class TestExplainCase(unittest.TestCase):
    def test_ensemble_probabilities_shapley_efficiency_and_occlusion(self):
        rng = np.random.default_rng(1)
        with tempfile.TemporaryDirectory() as tmp:
            ens = tiny_ensemble(Path(tmp))
            meta, _ = prepare_metadata(40, "male", "back")
            cls = rng.normal(size=4).astype(np.float32)
            occl = rng.normal(size=(64, 4)).astype(np.float32)
            r = explain_case(ens, cls, occl, rng.normal(size=(256, 4)), meta)
            members = [predict_proba(m, ens.member_inputs(k, cls[None], meta))[0] for (k, _), m in ens.members.items()]
            np.testing.assert_allclose(r["probabilities"], np.mean(members, axis=0), atol=1e-12)
            self.assertLess(r["efficiency_gap"], 1e-6)  # sum of Shapley values = p - background average (float32 batch noise)
            t = r["predicted_index"]
            p_occ = ens.predict_proba(occl, pd.concat([meta] * 64, ignore_index=True))[:, t]
            np.testing.assert_allclose(r["occlusion_map"].ravel(), r["probabilities"][t] - p_occ, atol=1e-12)
            self.assertEqual(r["eigencam"].shape, (16, 16))
            # each member is explained against ITS OWN fold's background (the two folds' backgrounds differ)
            from src.explain.xai import coalition_value, exact_group_shapley
            expected = []
            for (k, _), m in ens.members.items():
                xi, xc = ens.member_inputs(k, cls[None], meta)
                head = lambda img, clin, mm=m: predict_proba(mm, (img.astype(np.float32), clin.astype(np.float32)))
                v = coalition_value(head, xi, xc, ens.backgrounds[k]["x_img"], ens.backgrounds[k]["x_clin"], groups_for(ens.clin_names))
                expected.append(exact_group_shapley(v, 4)[:, 0, :])
            np.testing.assert_allclose(r["shapley_all_classes"], np.mean(expected, axis=0), atol=1e-12)
            self.assertFalse(np.allclose(ens.backgrounds[0]["x_img"], ens.backgrounds[1]["x_img"]))
            with self.assertRaises(ValueError):
                prepare_metadata(40, "M", "back")
            self.assertEqual(sorted(c for g in groups_for(ens.clin_names) for c in g), list(range(len(ens.clin_names))))


class TestPipelineAndCaveats(unittest.TestCase):
    def test_pipeline_caveats_and_features(self):
        from src.explain.diagnose import (AGE_CAVEAT, CALIBRATION_CAVEAT, V1_PIPELINE, caveats_for, image_features, p9_caveats,
                                          pipeline_for)
        self.assertEqual(pipeline_for({}), V1_PIPELINE)
        v1 = ["P5 held-out: balanced accuracy 0.685"]
        self.assertEqual(caveats_for({}, v1), v1 + [CALIBRATION_CAVEAT, AGE_CAVEAT])
        p9 = p9_caveats(0.66, 0.639)  # as stored in the P9 manifest before P10
        text = " ".join(p9)
        self.assertNotIn("0.685", text)            # the P5 number is never attributed to a P9 ensemble
        self.assertIn("No held-out test estimate", text)
        self.assertIn("recoding of \"unknown\" to missing was not evaluated for this ensemble", text)
        # the report replaces the stored test caveat with the P10 result; the real artifact's caveat triggers it
        stored = json.loads((ROOT / "artifacts" / "attention_maskaug_ensemble_p9" / "manifest.json").read_text(encoding="utf-8"))
        for manifest in ({"caveats": p9}, stored):
            shown = caveats_for(manifest, v1)
            self.assertEqual(len(shown), len(manifest["caveats"]) + 2)  # + the calibration and young-patient caveats
            shown_text = " ".join(shown)
            self.assertIn("Under 30", shown_text)
            for label in ("not a performance estimate", "not the 15-member", "single members of the P5 ensemble"):
                self.assertIn(label, AGE_CAVEAT)  # true for both ensembles; F5_R4 label complete
            self.assertNotIn("this ensemble", AGE_CAVEAT)
            self.assertIn("not recalibrated", shown_text)
            self.assertIn("highest clean test balanced accuracy of P5's 12 arms", shown_text)  # the arm was chosen after P5
            p10 = next(c for c in shown if c.startswith("Test result (P10"))
            for label in ("post-hoc second use", "not a clean held-out estimate", "inconclusive", "+0.018", "-0.001",
                          "+0.006", "intervals do not account"):  # the owner's P10 labels and the selection-size clause
                self.assertIn(label, p10)
            self.assertNotIn("No held-out test estimate", shown_text)
            self.assertIn("Test result (P10", shown_text)
            self.assertIn("+0.018", shown_text)  # every C1 claim discloses the arm difference already seen in P5
            self.assertNotIn("0.685", shown_text)
        self.assertIn("balanced accuracy 0.660, macro-F1 0.639", " ".join(caveats_for(stored, v1)))  # kept from the manifest
        from src.explain.diagnose import missing_label
        self.assertIn("seen in training", missing_label("sex", 0.25))
        self.assertIn("never saw", missing_label("sex", 0.0))
        tokens = np.random.default_rng(0).normal(size=(3, 1370, 768)).astype(np.float32)
        self.assertEqual(image_features(tokens, "cls").shape, (3, 768))
        f = image_features(tokens, "cls+patch_mean")
        import torch  # exactly the extractor's operation (src/feature_extraction/dinov2_multiview.py)
        np.testing.assert_array_equal(f[:, 768:], torch.from_numpy(tokens)[:, 1:, :].mean(1).numpy())
        np.testing.assert_array_equal(f[:, :768], tokens[:, 0])
        with self.assertRaises(ValueError):
            pipeline_for({"pipeline": {**V1_PIPELINE, "views": ["orig", "hflip"]}})


if __name__ == "__main__":
    unittest.main()
