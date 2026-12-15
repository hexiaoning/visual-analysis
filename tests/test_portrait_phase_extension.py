import unittest
from unittest.mock import patch

import cv2
import numpy as np

import portrait_phase_extension as phase


class PhaseTest(unittest.TestCase):
    def setUp(self):
        self.kernel = np.ones((3, 3), np.float32)/9.
        self.image = np.random.default_rng(127).uniform(.1, .9, (24, 32, 3)).astype(np.float32)
        self.center = np.uint8(np.rint(self.image*255))
        self.raw = cv2.blur(self.center, (3, 3))
        self.scores = {f"{s}:{p}": .08 for s in (128, 256, 512)
                       for p in ("eye-left", "eye-right", "nose", "mouth")}

    def test_constant(self):
        for v in (0., .5, 1.):
            x = np.full_like(self.image, v)
            np.testing.assert_allclose(phase.phase_step(x, self.kernel), 0., atol=1.e-6)

    def test_channels_and_symmetry(self):
        delta = phase.phase_step(self.image, self.kernel)
        self.assertEqual(delta.shape, self.image.shape)
        self.assertTrue(np.isfinite(delta).all())
        self.assertGreater(np.std(delta), 1.e-4)
        np.testing.assert_array_equal(delta[..., 0], delta[..., 2])
        rotated = phase.phase_step(np.rot90(self.image), np.rot90(self.kernel))
        np.testing.assert_allclose(np.rot90(delta), rotated, atol=2.e-5)

    def test_identity_suppresses_proposals(self):
        step = phase.phase_step(self.image, np.ones((1, 1), np.float32))
        self.assertLess(np.abs(step).max(), .004)

    def test_invalid(self):
        for kernel in (np.ones((2, 3))/6., self.kernel*2, np.array([[.3, .5, .2]]),
                       np.array([[-1., 3., -1.]]), np.array([[np.nan]])):
            with self.assertRaises(ValueError):
                phase.phase_step(self.image, kernel)
        for x in (self.center, self.image[:4], self.image[..., 0], self.image*np.nan):
            with self.assertRaises(ValueError):
                phase.phase_step(x, self.kernel)

    def extend(self, compare, replay=lambda _: (.003, .012)):
        with patch.object(phase, "phase_step", return_value=.12*(self.image-.5)):
            return phase.extension(self.raw, self.center, self.kernel, replay, compare, .19)

    def test_different_regions_cannot_combine(self):
        forward = {**self.scores, "128:nose": .33}
        backward = {**self.scores, "512:mouth": .35}
        trial, gaps, keep = self.extend(lambda a, b: forward if a is self.center else backward)
        self.assertIsNotNone(trial)
        self.assertEqual(max(gaps.values()), .08)
        self.assertFalse(keep)

    def test_missing_or_invalid_region_blocks(self):
        for score in ({}, {**self.scores, "256:mouth": np.nan}, {**self.scores, "256:mouth": -1.}):
            trial, gaps, keep = self.extend(lambda a, b: score)
            self.assertIsNotNone(trial)
            self.assertFalse(keep)
            self.assertFalse(gaps)

    def test_replay_fallback_and_matching_region(self):
        seen = []
        def replay(image):
            seen.append(image.copy())
            return (.001, .019 if len(seen) == 1 else .014)
        values = {**self.scores, "128:nose": .2}
        trial, gaps, keep = self.extend(lambda a, b: values, replay)
        self.assertTrue(keep)
        self.assertEqual(gaps["128:nose"], .2)
        self.assertEqual(trial.scale, .75)
        self.assertEqual(len(seen), 2)
        np.testing.assert_array_equal(trial.pixels, seen[-1])

    def test_no_physical_trial(self):
        self.assertEqual(self.extend(lambda a, b: self.fail(), lambda _: (.006, .014)),
                         (None, {}, False))

    def test_no_weaker_or_duplicate_trial(self):
        for step in (np.zeros_like(self.image), -.1*(self.image-.5)):
            with patch.object(phase, "phase_step", return_value=step):
                result = phase.extension(self.raw, self.center, self.kernel,
                                         lambda _: (0., 0.), lambda a, b: self.fail(), .19)
            self.assertEqual(result, (None, {}, False))
