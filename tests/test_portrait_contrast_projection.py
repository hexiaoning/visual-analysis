from fractions import Fraction
import unittest

import numpy as np

from portrait_contrast_projection import fit_guarded_rgb_shift, project_guarded_rgb_shift
from portrait_preimage import BlockMeanCamera


class PortraitContrastProjectionTests(unittest.TestCase):
    def test_integer_shift_intervals_match_exhaustive_small_blocks(self):
        random = np.random.default_rng(44972)
        for gain in (Fraction(1), Fraction(3, 2), Fraction(-7, 8)):
            camera = BlockMeanCamera(2, gain, 128 if gain < 0 else 0)
            for trial in range(14):
                with self.subTest(gain=gain, trial=trial):
                    original = random.integers(0, 256, size=(2, 4, 3), dtype=np.uint8)
                    reference = random.integers(0, 256, size=original.shape, dtype=np.uint8)
                    raw = camera.forward(reference)
                    mask = random.random(original.shape[:2]) < .6
                    mask[0, 0] = True
                    shortest, interval = fit_guarded_rgb_shift(camera, raw, original, mask)
                    lower, upper = camera.bounds(raw)
                    p = original.astype(np.int64)
                    free = (~mask).reshape(1, 2, 2, 2).sum(axis=(1, 3))[..., None]
                    feasible = []
                    for shift in range(-int(p[mask].min()), 256-int(p[mask].max())):
                        locked = np.where(mask[..., None], p+shift, 0).reshape(1, 2, 2, 2, 3).sum(axis=(1, 3))
                        if np.all(locked <= upper) and np.all(locked+255*free >= lower):
                            feasible.append(shift)
                    if feasible:
                        self.assertEqual(feasible, list(range(interval[0], interval[1]+1)))
                        self.assertIn(shortest, feasible)
                        result = project_guarded_rgb_shift(camera, raw, original, mask, shortest)
                        np.testing.assert_array_equal(camera.forward(result), raw)
                        np.testing.assert_array_equal(result[mask].astype(int)-p[mask], shortest)
                    else:
                        self.assertEqual((shortest, interval), (None, None))

    def test_shift_protects_contrast_where_fixed_pixels_cannot_replay(self):
        camera = BlockMeanCamera(2)
        source = np.array([[[25, 30, 35], [40, 45, 50]], [[75, 80, 85], [25, 30, 35]]], dtype=np.uint8)
        reference = source + 28
        guard = np.ones(source.shape[:2], dtype=bool)
        observation = camera.forward(reference)
        offset, feasible = fit_guarded_rgb_shift(camera, observation, source, guard)
        self.assertEqual(feasible, (28, 28))
        self.assertEqual(offset, 28)
        np.testing.assert_array_equal(project_guarded_rgb_shift(camera, observation, source, guard, offset), reference)

    def test_gradient_repair_preserves_the_selected_shift(self):
        camera = BlockMeanCamera(4)
        source = np.full((8, 8, 3), 100, dtype=np.uint8)
        observation = camera.forward(source)
        guard = np.zeros(source.shape[:2], dtype=bool)
        guard[2:4, 2:4] = True
        initial = project_guarded_rgb_shift(camera, observation, source, guard, 40)
        for smooth in (False, True):
            with self.subTest(smooth=smooth):
                repaired = camera.project_gradient(observation, source, initial=initial, preserve=guard,
                                                  smooth_repair=smooth, iterations=16)
                np.testing.assert_array_equal(camera.forward(repaired), observation)
                np.testing.assert_array_equal(repaired[guard], initial[guard])
