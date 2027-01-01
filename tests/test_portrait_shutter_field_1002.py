import unittest

import numpy as np
from portrait_shutter_field_1002 import generate, project, relative, texture_states, camera_states


class ShutterTests(unittest.TestCase):
    def test_sums(self):
        raw = np.arange(256, dtype='uint8')
        candidates = np.random.default_rng(5).normal(127, 300, (4, 256))
        out = project(raw, candidates)
        np.testing.assert_array_equal(out.mean(0), raw)
        self.assertEqual(out.dtype, np.uint8)

    def test_preserve_feasible(self):
        raw = np.full((8, 8, 3), 100, 'uint8')
        states = np.stack([raw-60, raw+60, raw-21, raw+21])
        np.testing.assert_array_equal(project(raw, states), states)

    def test_translation(self):
        raw = np.full((512, 512, 3), 100, 'uint8')
        f = relative(np.full((512, 512, 2), 12., 'f'))
        np.testing.assert_array_equal(f, 0.)
        result = generate(raw, raw+50, np.stack([f]*4))
        np.testing.assert_array_equal(result, np.stack([raw]*4))

    def test_validation(self):
        with self.assertRaises(ValueError):
            project(np.ones(5), np.ones((4, 5)))
        with self.assertRaises(ValueError):
            relative(np.full((512, 512, 2), np.nan))

    def test_camera_coordinates(self):
        anchor = np.random.default_rng(9).integers(0, 255, (512, 512, 3), dtype='uint8')
        raw = np.rint(np.mean([np.roll(anchor, (u, 2*u), axis=(0, 1))
                              for u in (-3, -1, 1, 3)], 0)).astype('uint8')
        path, witness, aligned = camera_states(raw, anchor, np.zeros((4, 512, 512, 2), 'f'))
        np.testing.assert_array_equal(path, np.outer([-3, -1, 1, 3], [2, 1]))
        np.testing.assert_array_equal(witness.mean(0), raw)
        self.assertLess(np.abs(aligned[:, 16:-16, 16:-16].astype('f')-anchor[16:-16, 16:-16]).mean(), 1.)

    def test_texture_sum(self):
        frames = np.random.default_rng(9).integers(0, 255, (4, 48, 48, 3), dtype='uint8')
        out = texture_states(frames[0], frames, frames[:2])
        np.testing.assert_array_equal(out.mean(0), frames[0])