import unittest
from itertools import combinations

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
        m2, r = eigencam(tokens, return_r=True)
        np.testing.assert_array_equal(m, m2)
        self.assertGreater(abs(r), 0.5)

    def test_blocks_and_occlusion(self):
        b = to_blocks(np.arange(256.0).reshape(16, 16))
        self.assertEqual(b.shape, (GRID, GRID))
        self.assertEqual(b[0, 1], np.arange(256.0).reshape(16, 16)[0:2, 2:4].mean())  # row-major, not transposed
        px = torch.ones(3, 224, 224)
        out = occlude(px, [0, 63])
        self.assertEqual(float(out[:, :28, :28].abs().sum()), 0.0)
        self.assertEqual(float(out[:, -28:, -28:].abs().sum()), 0.0)
        self.assertEqual(float(out.sum()), 3 * (224 * 224 - 2 * 28 * 28))
        one = occlude(px, [1])  # block 1 = row 0, column 1
        self.assertEqual(float(one[:, 0:28, 28:56].abs().sum()), 0.0)
        self.assertEqual(float(one.sum()), 3 * (224 * 224 - 28 * 28))
        np.testing.assert_allclose(occlusion_map(0.9, np.full(64, 0.4)), np.full((8, 8), 0.5))

    def test_paths_follow_the_order(self):
        px = torch.ones(3, 224, 224)
        order = np.arange(64)[::-1]  # blocks 63, 62, ... first
        dele = curve_images(px, order, steps=8, mode="deletion")
        ins = curve_images(px, order, steps=8, mode="insertion")
        removed = occlude(torch.zeros(3, 224, 224) + 1, range(56, 64))
        torch.testing.assert_close(dele[1], removed)        # first step removes the top-ranked blocks 56..63
        torch.testing.assert_close(ins[1], 1 - removed)     # first step reveals exactly blocks 56..63

    def test_insertion_equals_reversed_deletion(self):
        rng = np.random.default_rng(1)
        px = torch.tensor(rng.normal(size=(3, 224, 224)), dtype=torch.float32)
        order = rng.permutation(64)
        dele_rev = curve_images(px, order[::-1], steps=8, mode="deletion")
        ins = curve_images(px, order, steps=8, mode="insertion")
        torch.testing.assert_close(dele_rev, ins.flip(0), rtol=0, atol=0)
        curve = rng.random(9)
        self.assertAlmostEqual(auc(curve), auc(curve[::-1]))  # so insertion AUC(O) = deletion AUC(reversed O)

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

    def test_coalition_value_pairs_rows_like_a_brute_force_loop(self):
        rng = np.random.default_rng(3)
        x_img, x_clin = rng.normal(size=(3, 2)), rng.normal(size=(3, 3))
        bg_img, bg_clin = rng.normal(size=(4, 2)), rng.normal(size=(4, 3))
        groups = [[0], [1, 2]]

        def head(img, clin):
            z = img[:, 0] * clin[:, 1] + np.sin(img[:, 1]) - clin[:, 2] * clin[:, 0]
            p = 1 / (1 + np.exp(-z))
            return np.stack([p, 1 - p], axis=1)

        value = coalition_value(head, x_img, x_clin, bg_img, bg_clin, groups, chunk=5)
        for s in [frozenset(c) for k in range(4) for c in combinations(range(3), k)]:
            expected = np.zeros((3, 2))
            for i in range(3):
                for j in range(4):
                    img = x_img[i] if 0 in s else bg_img[j]
                    clin = bg_clin[j].copy()
                    for g, cols in enumerate(groups, start=1):
                        if g in s:
                            clin[cols] = x_clin[i, cols]
                    expected[i] += head(img[None], clin[None])[0] / 4
            np.testing.assert_allclose(value(s), expected, atol=1e-12)
        np.testing.assert_allclose(value(frozenset({0, 1, 2})), head(x_img, x_clin), atol=1e-12)
        with self.assertRaises(ValueError):  # a clinical column left out of every group
            coalition_value(head, x_img, x_clin, bg_img, bg_clin, [[0], [1]])


class TestOtherSizes(unittest.TestCase):
    """P9 prototype at 518 px: the grids follow the input; 224 px is unchanged (multiples of 28)."""

    def test_eigencam_grid_from_token_count(self):
        rng = np.random.default_rng(0)
        self.assertEqual(eigencam(rng.normal(size=(37 * 37, 768))).shape, (37, 37))
        with self.assertRaises(ValueError):
            eigencam(rng.normal(size=(300, 768)))

    def test_occlusion_edges(self):
        from src.explain.xai import block_edges
        self.assertEqual(block_edges(224), [28 * i for i in range(9)])
        e = block_edges(518)
        self.assertEqual(e, [0, 65, 130, 194, 259, 324, 389, 453, 518])
        self.assertTrue(torch.equal(occlude(torch.ones(3, 518, 518), range(64)), torch.zeros(3, 518, 518)))
        px = torch.ones(3, 518, 518)
        out = occlude(px, [63])
        self.assertEqual(float(out[:, e[7]:, e[7]:].abs().sum()), 0.0)
        self.assertEqual(int((out == 0).sum()), 3 * (518 - e[7]) ** 2)


if __name__ == "__main__":
    unittest.main()
