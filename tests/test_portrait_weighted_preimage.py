import unittest

import numpy as np

from portrait_preimage import BlockMeanCamera
from portrait_weighted_preimage import minimum_region_change, project_weighted_preimage


class PortraitWeightedPreimageTests(unittest.TestCase):
    def test_minimum_region_change_accounts_for_the_other_pixels_capacity(self):
        camera = BlockMeanCamera(2)
        picture = np.zeros((2, 2, 3), np.uint8)
        valid = np.full_like(picture, 225)
        region = np.array([[True, False], [False, False]])
        obs = camera.forward(valid)
        self.assertEqual(minimum_region_change(camera, obs, picture, region), 133.)
        self.assertEqual(minimum_region_change(camera, obs, picture, region, fixed=valid), 135.)

    def test_soft_protection_moves_edits_outside_the_region_and_keeps_each_sum(self):
        camera = BlockMeanCamera(4)
        picture = np.zeros((8, 8, 3), np.uint8)
        valid = np.full_like(picture, 100)
        region = np.tile([True, False, False, True], (8, 2))
        result = project_weighted_preimage(camera, picture, valid, region, weight=12., chroma=3.,
                                           smoothness=1., iterations=48)
        np.testing.assert_array_equal(camera.blocks(result).sum(axis=1), camera.blocks(valid).sum(axis=1))
        self.assertLess(float(result[region].mean()), 60.)
        self.assertGreater(float(result[~region].mean()), 140.)

    def test_saturated_and_nearly_saturated_blocks_keep_exact_integer_sums(self):
        camera = BlockMeanCamera(5)
        rng = np.random.default_rng(48713)
        picture = rng.integers(0, 256, (10, 15, 3), dtype=np.uint8)
        valid = np.full_like(picture, 255)
        valid[:, :5] = 0
        valid[2, 7] -= 1
        valid[6, 2] += 1
        mask = rng.random(valid.shape[:2])
        result = project_weighted_preimage(camera, picture, valid, mask, weight=7., chroma=5., smoothness=6.)
        np.testing.assert_array_equal(camera.blocks(result).sum(axis=1), camera.blocks(valid).sum(axis=1))

    def test_transition_priority_smooths_corrections_without_changing_sums(self):
        camera = BlockMeanCamera(4)
        picture = np.zeros((8, 8, 3), np.uint8)
        valid = np.full_like(picture, 90)
        soft = np.tile([0., .5, 1., .5], (8, 2))
        uniform = project_weighted_preimage(camera, picture, valid, soft, weight=8., chroma=0., smoothness=1.)
        tapered = project_weighted_preimage(camera, picture, valid, soft, weight=8., chroma=0., smoothness=1.,
                                            iterations=54, transition_weight=30.)
        np.testing.assert_array_equal(camera.blocks(tapered).sum(axis=1), camera.blocks(valid).sum(axis=1))
        halo = np.maximum(soft[:, 1:]*(1.-soft[:, 1:]), soft[:, :-1]*(1.-soft[:, :-1]))
        def edge_energy(image):
            return (np.square(np.diff(image.astype(np.float64), axis=1))*halo[..., None]).sum()
        self.assertLess(edge_energy(tapered), edge_energy(uniform))
