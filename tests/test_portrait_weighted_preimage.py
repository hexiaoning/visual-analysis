import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from portrait_preimage import BlockMeanCamera
from portrait_weighted_preimage import minimum_region_change, project_structural_preimage, project_weighted_preimage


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

    def test_structural_projection_uses_the_full_quantization_interval(self):
        camera = BlockMeanCamera(4)
        seed = np.full((8, 8, 3), 100, np.uint8)
        draft = np.full_like(seed, 40)
        raw = camera.forward(seed)
        result = project_structural_preimage(camera, raw, draft, initial=seed, smoothness=0.,
                                             contrast_weight=0., iterations=4)
        low, _ = camera.bounds(raw)
        np.testing.assert_array_equal(camera.forward(result), raw)
        np.testing.assert_array_equal(camera.blocks(result).sum(axis=1), low.ravel())

    def test_signed_contrast_term_preserves_more_of_a_conflicting_edge(self):
        camera = BlockMeanCamera(4)
        draft = np.full((8, 8, 3), 110, np.uint8)
        draft[:, 4:] = 135
        raw = np.full((2, 2, 3), 155, np.uint8)
        raw[:, 1] = 105
        seed = camera.project_smooth(raw, draft)
        unguarded, guarded = [
            project_structural_preimage(camera, raw, draft, initial=seed, smoothness=4.,
                                         contrast_weight=weight, iterations=80)
            for weight in (0., 40.)
        ]
        for candidate in (unguarded, guarded):
            np.testing.assert_array_equal(camera.forward(candidate), raw)
        def central_edge(image):
            return image[:, 4].mean() - image[:, 3].mean()
        self.assertGreater(central_edge(guarded), central_edge(unguarded) + 5.)

    def test_sensor_boundary_penalty_reduces_an_artificial_seam(self):
        camera = BlockMeanCamera(4)
        draft = np.full((8, 8, 3), 90, np.uint8)
        raw = np.full((2, 2, 3), 70, np.uint8)
        raw[:, 1] = 110
        seed = camera.project(raw, draft)
        no_grid, smooth_grid = [
            project_structural_preimage(camera, raw, draft, initial=seed, smoothness=4.,
                                         boundary_smoothness=penalty, iterations=80)
            for penalty in (None, 36.)
        ]
        np.testing.assert_array_equal(camera.forward(smooth_grid), raw)
        seam = lambda image: np.abs(image[:, 4].astype(np.float32) - image[:, 3]).mean()
        self.assertLess(seam(smooth_grid), seam(no_grid))

    def test_structural_projection_handles_clipping_and_infeasible_camera_inputs(self):
        camera = BlockMeanCamera(3)
        rng = np.random.default_rng(870)
        draft = rng.integers(0, 256, (6, 6, 3), dtype=np.uint8)
        raw = np.array([[[0, 255, 33], [255, 0, 24]], [[255, 0, 241], [0, 255, 12]]], np.uint8)
        image = project_structural_preimage(camera, raw, draft)
        np.testing.assert_array_equal(camera.forward(image), raw)
        np.testing.assert_array_equal(project_structural_preimage(camera, raw, image), image)
        with self.assertRaises(ValueError):
            project_structural_preimage(BlockMeanCamera(3, gain=0), raw, draft)

    def test_structural_auto_retries_on_cpu_when_gpu_inference_fails(self):
        camera = BlockMeanCamera(32)
        draft = np.full((256, 256, 3), 40, np.uint8)
        seed = np.full_like(draft, 100)
        raw = camera.forward(seed)
        expected = project_structural_preimage(camera, raw, draft, initial=seed, iterations=12, device="cpu")
        broken = Mock(side_effect=RuntimeError("device became unavailable"))
        backend = SimpleNamespace(StructuralGpuGradient=Mock(return_value=broken))
        with patch.dict(sys.modules, {"portrait_structural_gpu": backend}):
            actual = project_structural_preimage(camera, raw, draft, initial=seed, iterations=12)
        broken.assert_called_once()
        np.testing.assert_array_equal(actual, expected)
