import unittest

import numpy as np
import pandas as pd
import torch
from PIL import Image

from src.data.dataset import PROJECT_ROOT

IMAGES = PROJECT_ROOT / "data" / "raw" / "HAM10000" / "images"
SAMPLE = ["ISIC_0024306.jpg", "ISIC_0024307.jpg"]
IMAGENET_STD = [0.229, 0.224, 0.225]


def available() -> bool:
    try:
        from src.feature_extraction.cnn_extractor import load_geometry_processor
        load_geometry_processor()
        return (IMAGES / SAMPLE[0]).exists()
    except Exception:
        return False


@unittest.skipUnless(available(), "DINOv2 processor or images not available locally")
class TestCnnExtractor(unittest.TestCase):
    def test_pipeline_reproduces_the_cached_dinov2_preprocessing(self):
        from transformers import AutoImageProcessor
        from src.feature_extraction.cnn_extractor import GEOMETRY, load_geometry_processor, pixel_values
        full = AutoImageProcessor.from_pretrained(GEOMETRY["repo"], revision=GEOMETRY["revision"], local_files_only=True)
        images = [Image.open(IMAGES / f).convert("RGB") for f in SAMPLE]
        torch.testing.assert_close(pixel_values(images, load_geometry_processor(), full),
                                   full(images=images, return_tensors="pt")["pixel_values"], rtol=0, atol=1e-6)

    def test_backbones_get_imagenet_normalisation_and_pooled_features(self):
        from src.feature_extraction.cnn_extractor import (BACKBONES, extract, load_backbone, load_geometry_processor,
                                                          normalisation_record, pixel_values)
        geometry = load_geometry_processor()
        images = [Image.open(IMAGES / f).convert("RGB") for f in SAMPLE]
        raw = geometry(images=images, return_tensors="pt")["pixel_values"]
        mean, std = torch.tensor([0.485, 0.456, 0.406])[:, None, None], torch.tensor(IMAGENET_STD)[:, None, None]
        for name, spec in BACKBONES.items():
            try:
                model, proc = load_backbone(name)  # raises if any backbone weight is missing
            except OSError:
                self.skipTest(f"{name} weights not cached")
            # EfficientNet's processor divides by std twice (std ~0.479); the net effect must be ImageNet std.
            np.testing.assert_allclose(normalisation_record(proc)["effective_std"], IMAGENET_STD, atol=1e-3)
            torch.testing.assert_close(pixel_values(images, geometry, proc), (raw - mean) / std, rtol=0, atol=5e-3)
            feats = extract(pd.DataFrame({"image_file": SAMPLE}), IMAGES, name, geometry, model, proc, batch_size=2)
            self.assertEqual(feats.shape, (2, spec["dim"]))
            self.assertFalse(any(p.requires_grad for p in model.parameters()))


if __name__ == "__main__":
    unittest.main()
