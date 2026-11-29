import unittest

import numpy as np
import torch

from src.explain.xai import (GRID, auc, coalition_value, curve_images, eigencam, exact_group_shapley, occlude,
                             occlusion_map, to_blocks)


class TestImageExplanations(unittest.TestCase):
    def test_eigencam_finds_the_dominant_direction_with_a_fixed_sign(self):
        rng = np.random.default_rng(0)
        tokens = rng.normal(scale=0.1, size=(256, 768))
        strong = np.zeros(256)
        strong[:32] = 1.0  # first two patch rows carry a strong shared direction
        tokens += np.outer(strong, rng.normal(size=768)) * 5
        m = eigencam(tokens)
        self.assertEqual(m.shape, (16, 16))
        self.assertGreater(m[:2].mean(), m[2:].mean())  # sign fixed towards the strong tokens
        self.assertAlmostEqual(float(m.min()), 0.0)
        self.assertAlmostEqual(float(m.max()), 1.0)

    def test_blocks_and_occlusion(self):
        self.assertEqual(to_blocks(np.ones((16, 16))).shape, (GRID, GRID))
        px = torch.ones(3, 224, 224)
        out = occlude(px, [0, 63])
        self.assertEqual(float(out[:, :28, :28].abs().sum()), 0.0)
        self.assertEqual(float(out[:, -28:, -28:].abs().sum()), 0.0)
        self.assertEqual(float(out.sum()), 3 * (224 * 224 - 2 * 28 * 28))
        np.testing.assert_allclose(occlusion_map(0.9, np.full(64, 0.4)), np.full((8, 8), 0.5))

    def test_deletion_and_insertion_paths(self):
        px = torch.ones(3, 224, 224)
        order = np.arange(64)
        dele = curve_images(px, order, steps=8, mode="deletion")
        ins = curve_images(px, order, steps=8, mode="insertion")
        self.assertEqual(len(dele), 9)
        self.assertEqual(float(dele[0].sum()), float(px.sum()))  # nothing removed yet
        self.assertEqual(float(dele[-1].abs().sum()), 0.0)        # everything removed
        self.assertEqual(float(ins[0].abs().sum()), 0.0)         # starts fully occluded
        self.assertEqual(float(ins[-1].sum()), float(px.sum()))   # ends fully revealed
        self.assertAlmostEqual(auc([1.0, 1.0, 1.0]), 1.0)
        self.assertAlmostEqual(auc([0.0, 1.0]), 0.5)


class TestExactShapley(unittest.TestCase):
    def test_additive_game_recovers_each_contribution(self):
        contrib = np.array([3.0, -1.0, 0.5, 2.0])
        phi = exact_group_shapley(lambda s: np.array([sum(contrib[list(s)])]), 4)
        np.testing.assert_allclose(phi[:, 0], contrib)

    def test_efficiency_for_a_model_with_interactions(self):
        x_img, x_clin = np.array([[1.0, 2.0]]), np.array([[1.0, 0.0, 3.0]])
        bg_img, bg_clin = np.array([[0.0, 0.0], [1.0, 1.0]]), np.array([[0.0, 1.0, 0.0], [2.0, 0.0, 1.0]])

        def head(img, clin):  # nonlinear, with interactions, returns 2 "class probabilities"
            z = img[:, 0] * clin[:, 0] + np.tanh(img[:, 1] + clin[:, 2]) + clin[:, 1]
            p = 1 / (1 + np.exp(-z))
            return np.stack([p, 1 - p], axis=1)

        value = coalition_value(head, x_img, x_clin, bg_img, bg_clin, groups=[[0], [1], [2]])
        phi = exact_group_shapley(value, 4)
        full, empty = value(frozenset({0, 1, 2, 3})), value(frozenset())
        np.testing.assert_allclose(phi.sum(0), full - empty, atol=1e-12)
        np.testing.assert_allclose(full, head(x_img, x_clin), atol=1e-12)  # all players present = the model


if __name__ == "__main__":
    unittest.main()
