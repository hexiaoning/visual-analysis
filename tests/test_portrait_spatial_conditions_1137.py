import unittest

import numpy as np

from portrait_spatial_conditions_1137 import field, vary


class SpatialConditions(unittest.TestCase):
    def test_local_and_opposite(self):
        x, y = field(128, 8., 230, 370)
        u, v = field(128, -8., 230, 370)
        rows, cols = np.indices((128, 128), dtype='f')
        np.testing.assert_array_equal(x, cols)
        np.testing.assert_array_equal(u, cols)
        np.testing.assert_allclose(y+v, 2*rows, atol=1.e-5)
        self.assertGreater(y[60, 48], 60)
        self.assertLess(y[95, 64], 95)
        self.assertLess(np.max(np.abs(y[:, 0]-rows[:, 0])), .01)

    def test_unchanged_style_and_input(self):
        rng = np.random.default_rng(137)
        a = np.full((512, 512, 3), 100, np.uint8)
        codes = [np.zeros((1, 8192), 'f')]
        for size in (8, 16, 32, 64, 128, 256, 512):
            codes.extend(rng.normal(size=(1, 4, size, size)).astype('f') for _ in range(2))
        copy = [v.copy() for v in codes]
        neutral = vary(codes, a, 0.)
        changed = vary(codes, a, 7.)
        for i in range(15):
            np.testing.assert_array_equal(neutral[i], copy[i])
            np.testing.assert_array_equal(codes[i], copy[i])
            self.assertEqual(np.array_equal(changed[i], codes[i]), i < 3 or i >= 13)

    def test_bounds(self):
        for args in [(12, 2., 240, 370), (32, np.nan, 240, 370), (64, 4., 90, 370)]:
            with self.assertRaises(ValueError):
                field(*args)

    def test_combinations(self):
        from portrait_preimage import BlockMeanCamera
        from portrait_spatial_conditions_1137 import combinations_for
        cam = BlockMeanCamera(16)
        obs = np.full((32, 32, 3), 128, np.uint8)
        x = np.full((512, 512, 3), 128, np.uint8)
        bank = np.stack([x, x, x])
        bank[1, ::2] += 32
        bank[1, 1::2] -= 32
        bank[2, :, ::2] += 32
        bank[2, :, 1::2] -= 32
        combined = list(combinations_for(obs, bank))
        self.assertEqual(len(combined), 6)
        for (i, j), pic in combined:
            np.testing.assert_array_equal(cam.forward(pic), obs)
            np.testing.assert_array_equal(pic[:256], bank[i, :256])
            np.testing.assert_array_equal(pic[352:], bank[j, 352:])
        bank[0, 0:32] = 0
        with self.assertRaises(ValueError):
            list(combinations_for(obs, bank))