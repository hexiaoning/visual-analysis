import unittest

import numpy as np

from portrait_oriented_bank import features, synthesize, proposals


class OrientedBankTest(unittest.TestCase):
    def setUp(self):
        self.y = np.random.default_rng(61).uniform(0., 255., (192, 192)).astype('f')
        self.grid = np.indices((192, 192), dtype='f')[::-1].transpose(1, 2, 0).copy()

    def test_synthetic_times(self):
        blur, frames = synthesize(self.y, [6., 0.])
        np.testing.assert_array_equal(frames[:, 100, 100], self.y[100, [97, 99, 101, 103]])
        self.assertAlmostEqual(float(blur[100, 100]), float(self.y[100, 97:104].mean()), places=4)
        reverse, rev = synthesize(self.y, [-6., 0.])
        np.testing.assert_allclose(blur, reverse, atol=.0001)
        np.testing.assert_array_equal(frames, rev[::-1])

    def test_constant(self):
        m = self.grid[:3, :4]
        x, s = features(np.ones_like(self.y), m, np.zeros_like(m))
        self.assertEqual(x.shape, (3, 4, 105))
        np.testing.assert_array_equal(x, 0)
        np.testing.assert_array_equal(s, 4)

    def test_rotated_frame(self):
        p = self.grid[80:90, 80:90].copy()
        field = np.full_like(p, [8., 0.])
        x, s = features(self.y, p, field)
        rot = np.stack([191-p[..., 1], p[..., 0]], 2)
        z, t = features(np.rot90(self.y, -1), rot, np.full_like(p, [0., 8.]))
        np.testing.assert_allclose(x, z, atol=1.e-5)
        np.testing.assert_allclose(s, t, atol=1.e-5)

    def test_invalid(self):
        with self.assertRaises(ValueError):
            synthesize(self.y, [1., np.nan])
        with self.assertRaises(ValueError):
            features(self.y, self.grid, self.grid[1:])
        with self.assertRaises(ValueError):
            list(proposals(np.zeros((512, 512, 3), 'uint8'), [], 0))