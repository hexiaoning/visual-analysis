import unittest

import numpy as np

from portrait_pyramid_950 import fit, propose, restore_set
from portrait_shared_observation_942 import observe


class TestPyramid(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(950)
        cls.model = fit(rng.integers(0, 256, (64, 64, 64), np.uint8))
        cls.obs = rng.integers(0, 32, (16, 16), np.uint8)

    def test_extremes(self):
        for x in [self.obs, np.zeros_like(self.obs), np.full_like(self.obs, 31)]:
            y = propose(x, self.model)
            self.assertEqual(y.shape, (3, 64, 64))
            self.assertTrue((y.reshape(3, 16, 4, 16, 4).sum((2, 4))//128 == x).all())

    def test_innovations(self):
        a, b = [propose(self.obs, self.model, k) for k in (1, 2)]
        np.testing.assert_array_equal(a[0], b[0])
        self.assertFalse(np.array_equal(a[1], b[1]))
        self.assertFalse(np.array_equal(a[1], a[2]))

    def test_callbacks(self):
        o = self.obs
        pics, keep, sharp, score = restore_set(
            o, self.model, lambda x: (x*8+3).repeat(32, 0).repeat(32, 1), lambda x: x)
        self.assertEqual(pics.shape, (7, 512, 512))
        self.assertTrue(np.isfinite([sharp, score]).all())
        self.assertEqual(len(set(keep)), len(keep))
        for p in pics:
            np.testing.assert_array_equal(observe(p, 16, 32), o)

    def test_invalid(self):
        with self.assertRaises(ValueError):
            fit(np.zeros((47, 64, 64)))
        with self.assertRaises(ValueError):
            propose(self.obs+32, self.model)
