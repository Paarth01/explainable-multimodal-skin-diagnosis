import unittest
from pathlib import Path

import pandas as pd
import torch
from PIL import Image

from src.data.dataset import PROJECT_ROOT

IMAGES = PROJECT_ROOT / "data" / "raw" / "HAM10000" / "images"
SAMPLE = ["ISIC_0024306.jpg", "ISIC_0024307.jpg"]


def weights_cached() -> bool:
    try:
        from src.feature_extraction.cnn_extractor import load_geometry_processor
        load_geometry_processor()
        return (IMAGES / SAMPLE[0]).exists()
    except Exception:
        return False


@unittest.skipUnless(weights_cached(), "DINOv2 processor or images not available locally")
class TestCnnExtractor(unittest.TestCase):
    def test_geometry_matches_cached_dinov2_preprocessing(self):
        from transformers import AutoImageProcessor
        from src.feature_extraction.cnn_extractor import GEOMETRY, load_geometry_processor, pixel_values
        full = AutoImageProcessor.from_pretrained(GEOMETRY["repo"], revision=GEOMETRY["revision"], local_files_only=True)
        images = [Image.open(IMAGES / f).convert("RGB") for f in SAMPLE]
        ours = pixel_values(images, load_geometry_processor(), torch.tensor(full.image_mean), torch.tensor(full.image_std))
        torch.testing.assert_close(ours, full(images=images, return_tensors="pt")["pixel_values"], rtol=0, atol=1e-6)

    def test_backbones_load_completely_and_produce_pooled_features(self):
        from src.feature_extraction.cnn_extractor import BACKBONES, extract, load_backbone, load_geometry_processor
        frame = pd.DataFrame({"image_file": SAMPLE})
        for name, spec in BACKBONES.items():
            try:
                model, mean, std = load_backbone(name)  # raises if any backbone weight is missing
            except OSError:
                self.skipTest(f"{name} weights not cached")
            feats = extract(frame, IMAGES, name, load_geometry_processor(), model, mean, std, batch_size=2)
            self.assertEqual(feats.shape, (2, spec["dim"]))
            self.assertFalse(any(p.requires_grad for p in model.parameters()))


if __name__ == "__main__":
    unittest.main()
