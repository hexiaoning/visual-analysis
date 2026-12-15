import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np

import portrait_joint_recipes as pairing
import portrait_joint_heads as joint
import portrait_posterior_cover as cover
import portrait_region_cover as regions
import portrait_residual_modes as modes
import portrait_screen_generator as screen


class CoverTests(unittest.TestCase):
    def test_budget_rescues_an_uncommon_appearance(self):
        # The two superficially highest-mean proposals miss the same event.
        scores = np.array([[.8, .9, .2]]*90+[[.1, .1, .95]]*10)
        self.assertEqual(cover.choose(scores, 2, lambda i, j: True), (0, 2))
        self.assertEqual(cover.choose(scores, 2, lambda i, j: True, required=()), (1, 2))
        self.assertEqual(cover.choose(scores, 1, lambda i, j: True), (0,))

    def test_replay_exclusions_and_all_pair_constraints(self):
        scores = np.eye(5)
        def different(i, j):
            return {i, j} not in ({0, 1}, {2, 3})
        self.assertEqual(cover.choose(scores, 5, different), (0, 2, 4))
        self.assertEqual(cover.choose(scores, 5, different, eligible=[0, 1, 2, 3]), (0, 2))
        self.assertEqual(cover.choose(scores, 3, lambda *_: False), (0,))

    def test_invalid_inputs(self):
        for bad in ([0, 0], [1, 2], [0, 3], []):
            with self.assertRaises(ValueError):
                cover.choose(np.eye(3), 1, Mock(), eligible=bad)
        with self.assertRaises(ValueError):
            cover.choose(np.full((5, 5), np.nan), 2, Mock())
        for spread in ([-1., 1., 1.], np.inf, [3., 4.]):
            with self.assertRaises(ValueError):
                cover.samples(np.ones((3, 2, 1)), spread=spread)

    def test_antithetic_and_shared_samples(self):
        response = np.random.default_rng(1).normal(size=(3, 35, 8)).astype(np.float32)
        for side, spread in cover.SPREAD.items():
            samples = cover.samples(response, spread)
            np.testing.assert_allclose(samples.mean(0), response[:, 0].mean(0), atol=2.e-6)
            np.testing.assert_allclose(samples[:, 1:4], cover.samples(response[:, :, 1:4], spread), atol=4.e-6)
            np.testing.assert_allclose(regions._separate(response, side).mean(0), samples, atol=7.e-6)
        self.assertEqual(cover.loss(np.zeros(12)), 0.)

    def test_accuracy_limited_by_whole_images(self):
        # Every region has a perfect response somewhere. Only the two
        # mixed recipes can cover these appearances with a single image.
        zones = np.zeros((3, 6, 3))
        zones[0, :3, 1] = zones[1:, :3, 2] = 1.
        zones[0, 3:, 2] = zones[1:, 3:, 1] = 1.
        self.assertEqual(set(pairing.refine(zones, [0, 1, 2])), {(1, 2, 2), (2, 1, 1)})
        self.assertEqual(regions.recipes(zones, [0]), [])
        self.assertTrue(all(2 not in recipe for recipe in regions.recipes(zones, [0, 1])))
        self.assertFalse(regions.recipes(np.ones_like(zones), [0, 1, 2]))

    def test_compose_preserves_observation_and_background(self):
        y, x = np.indices((512, 512))
        base = np.full((512, 512, 3), 112, np.uint8)
        dx = (x % 8-3.5)*10.
        dy = (y % 8-3.5)*10.
        pics = [base, np.uint8(base+dx[..., None]), np.uint8(base+dy[..., None])]
        for side in (16, 32):
            camera = joint.BlockMeanCamera(512//side)
            raw = camera.forward(base)
            mixed = regions.compose(raw, pics, (1, 2, 1))
            np.testing.assert_array_equal(camera.forward(mixed), raw)
            np.testing.assert_array_equal(mixed[:160], base[:160])
            np.testing.assert_array_equal(mixed[:, 448:], base[:, 448:])
            self.assertGreater(float(mixed[220:240, 180:210].std()), 10.)
            with self.assertRaises(ValueError):
                regions.compose(raw, [base, base+10], (1, 0, 1))

    def test_each_column_is_independent_of_the_other_candidates(self):
        rng = np.random.default_rng(34)
        pics = rng.integers(0, 256, (4, 128, 128, 3), np.uint8)
        model = {}
        for i, (t, b, l, r) in enumerate(modes.ZONES):
            model[f'centers{i}'] = np.zeros((2, 128), np.float32)
            model[f'factors{i}'] = rng.normal(size=(2, 4, (b-t)*(r-l))).astype(np.float32)
        result = cover.estimate(pics[0], pics, model, 16)
        np.testing.assert_allclose(result[:, 1:], cover.estimate(pics[0], pics[1:], model, 16),
                                   atol=5.e-6)

    def test_limit_preserves_fixed_views_and_checks_final_image(self):
        pic = np.full((512, 512, 3), 128, np.uint8)
        fixed = [(3, pic, {})]
        with patch.object(screen.shared, 'supported', side_effect=[False, True, True]), \
                patch.object(screen.patterns, 'supplement', return_value=lambda *_: True), \
                patch.object(cover, 'estimate', side_effect=[np.eye(2), np.array([[1.], [0.]])]):
            rows = screen.coverage_views(pic, fixed, [pic]*5, [1., 2., 1., 1., 1.],
                                         None, None, None, 1)
            self.assertEqual([k for k, _, _ in rows], [7])
        with self.assertRaises(ValueError):
            screen.analyze(pic, None, None, None, extra_limit=3)

    def test_exchange_does_not_drop_coverage_or_admit_excluded_branches(self):
        gen = np.random.default_rng(125)
        for _ in range(8):
            values = gen.standard_normal((3, 64, 6))
            allow = [0, 1, 2, 3, 5]
            target = values[:, :, allow].max(axis=2).mean(axis=0)

            def risk(plans):
                best = values[:, :, 0].mean(axis=0)
                for a, b, c in plans:
                    step = (values[0, :, a]+values[1, :, b]+values[2, :, c])/3.
                    best = np.maximum(best, step)
                return cover.loss(target-best)

            initial = regions.recipes(values, allow)
            refined = pairing.refine(values, allow)
            self.assertTrue(all(4 not in plan for plan in refined))
            self.assertLessEqual(risk(refined), risk(initial)+1.e-7)
