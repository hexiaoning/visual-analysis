import unittest

import numpy as np

from portrait_flow_956 import mode, trajectory, warp


class FlowTests(unittest.TestCase):
    def setUp(self):
        self.x = np.zeros((1, 12))
        self.f = np.zeros((1, 4, 512))
        self.f[0, :, 272] = [-3., -1., 1., 3.]

    def test_time_reversal(self):
        a = mode(self.x[0], self.x, self.f)
        b = mode(self.x[0], self.x, self.f[:, ::-1])
        np.testing.assert_allclose(a, b, atol=1e-5)
        self.assertAlmostEqual(a[8, 8, 0], 1.5*np.sqrt(5), places=5)

    def test_ignore_background_only_motion(self):
        f = np.roll(self.f, -16, axis=2)
        np.testing.assert_array_equal(mode(self.x[0], self.x, f), 0)

    def test_no_motion(self):
        img = np.random.default_rng(956).integers(256, size=(512, 512, 3), dtype=np.uint8)
        f = mode(self.x[0], self.x, self.f*0)
        np.testing.assert_array_equal(warp(img, f), img)

    def test_horizontal_displacement(self):
        img = np.zeros((512, 512, 3), np.uint8)
        img[:, 250] = 255
        f = np.zeros((16, 16, 2), 'f')
        f[:, :, 0] = 3
        np.testing.assert_array_equal(warp(img, f), np.roll(img, -3, axis=1))

    def test_bank_check(self):
        with self.assertRaises(ValueError):
            mode(self.x[0], self.x, self.f[:, :3])
        with self.assertRaises(ValueError):
            trajectory(None, self.f)

    def test_distance_conditioning(self):
        x = np.repeat(self.x, 24, axis=0)
        x[12:, 0] = 1
        f = np.repeat(self.f, 24, axis=0)
        f[12:] = np.roll(f[12:], 1, axis=2)
        self.assertEqual(mode(x[0], x, f)[8, 8, 1], 0)
        self.assertGreater(mode(x[-1], x, f)[8, 8, 1], 0)