import unittest

import numpy as np
import pandas as pd
import torch

from src.models.fusion import MODES, ClinicalLayout, FusionNet, apply_missing, attention_contributions
from src.preprocessing import ClinicalPreprocessor

TRAIN = pd.DataFrame({"age": [30, 50, 70, None], "sex": ["male", "female", "male", "unknown"],
                      "localization": ["back", "face", "trunk", "unknown"]})


def setup_prep():
    prep = ClinicalPreprocessor().fit(TRAIN)
    age_fill = (prep.age_median_ - prep.age_mean_) / prep.age_scale_
    return prep, prep.get_feature_names_out(), age_fill


def tiny(mode, **kw):
    _, names, age_fill = setup_prep()
    torch.manual_seed(0)
    return FusionNet(names, mode, age_fill=age_fill, d=8, heads=2, img_dim=16, **kw).eval()


def clinical_batch(n=6):
    prep, _, _ = setup_prep()
    rows = pd.DataFrame({"age": [25, 40, 60, 80, 35, 55][:n], "sex": (["male", "female"] * n)[:n],
                         "localization": (["back", "face", "trunk"] * n)[:n]})
    return torch.tensor(prep.transform(rows).to_numpy())


class TestMissingEncoding(unittest.TestCase):
    def test_masking_matches_preprocessor_encoding_of_missing_values(self):
        prep, names, age_fill = setup_prep()
        observed = clinical_batch(3)
        missing = torch.tensor(prep.transform(pd.DataFrame({"age": [None] * 3, "sex": [None] * 3,
                                                            "localization": [None] * 3})).to_numpy())
        change, value = ClinicalLayout(names).missing_encoding(age_fill)
        masked = apply_missing(observed, torch.ones(3, 3, dtype=torch.bool), change, value)
        np.testing.assert_allclose(masked.numpy(), missing.numpy(), atol=1e-6)

    def test_masking_one_group_leaves_the_others_unchanged(self):
        _, names, age_fill = setup_prep()
        L = ClinicalLayout(names)
        observed = clinical_batch(3)
        drop = torch.tensor([[False, True, False]] * 3)  # sex only
        masked = apply_missing(observed, drop, *L.missing_encoding(age_fill))
        untouched = [L.age_scaled, L.age_reliable, L.reliability[2]] + L.site
        torch.testing.assert_close(masked[:, untouched], observed[:, untouched])
        self.assertTrue((masked[:, L.sex_missing] == 1).all())
        self.assertTrue((masked[:, L.reliability[1]] == 0).all())


class TestFusionNet(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(1)
        self.x_img = torch.randn(6, 16)
        self.x_clin = clinical_batch()
        _, names, age_fill = setup_prep()
        self.all_missing = apply_missing(self.x_clin, torch.ones(6, 3, dtype=torch.bool),
                                         *ClinicalLayout(names).missing_encoding(age_fill))

    def test_every_mode_outputs_seven_logits(self):
        for mode in MODES:
            self.assertEqual(tiny(mode)(self.x_img, self.x_clin).shape, (6, 7), mode)

    def test_gated_with_reliability_mask_falls_back_exactly_to_image_path(self):
        m = tiny("gated", reliability_mask=True)
        with torch.no_grad():
            torch.testing.assert_close(m(self.x_img, self.all_missing), m.head(m.image_enc(self.x_img)))

    def test_attention_with_reliability_mask_ignores_unavailable_metadata(self):
        m = tiny("attention", reliability_mask=True)
        other = self.all_missing.clone()
        other[:, m.layout.age_scaled] = 5.0  # change a value whose flag says unavailable
        with torch.no_grad():
            torch.testing.assert_close(m(self.x_img, self.all_missing), m(self.x_img, other))
            _, w = m.fuse(self.x_img, self.all_missing)
        torch.testing.assert_close(w[:, 0], torch.ones(6))  # all attention on the image token

    def test_attention_without_reliability_mask_uses_metadata(self):
        m = tiny("attention")
        with torch.no_grad():
            self.assertFalse(torch.allclose(m(self.x_img, self.x_clin), m(self.x_img, self.all_missing)))

    def test_masking_augmentation_is_off_in_eval_mode(self):
        a, b = tiny("attention", mask_p=1.0), tiny("attention", mask_p=0.0)
        b.load_state_dict(a.state_dict())
        with torch.no_grad():
            torch.testing.assert_close(a(self.x_img, self.x_clin), b(self.x_img, self.x_clin))

    def test_attention_contributions_reconstruct_the_attention_output(self):
        m = tiny("attention")
        c = attention_contributions(m, self.x_img, self.x_clin)
        with torch.no_grad():
            img = m.image_enc(self.x_img)
            tokens = torch.cat([img.unsqueeze(1), m.clinical_tokens(self.x_clin)], dim=1)
            out, _ = m.attn(img.unsqueeze(1), tokens, tokens)
        torch.testing.assert_close(c["vectors"].sum(1) + m.attn.out_proj.bias, out[:, 0], rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(c["residual"], img.norm(dim=1))

    def test_clinical_off_ignores_metadata_entirely(self):
        m = tiny("attention", reliability_mask=True, clinical_off=True)
        with torch.no_grad():
            torch.testing.assert_close(m(self.x_img, self.x_clin), m(self.x_img, self.all_missing))

    def test_only_used_components_are_built(self):
        self.assertFalse(hasattr(tiny("image"), "age_enc"))
        self.assertFalse(hasattr(tiny("clinical"), "image_enc"))

    def test_reliability_mask_rejected_for_concat(self):
        _, names, _ = setup_prep()
        with self.assertRaises(ValueError):
            FusionNet(names, "concat", reliability_mask=True)


if __name__ == "__main__":
    unittest.main()
