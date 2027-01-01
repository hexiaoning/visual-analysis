import unittest

import numpy as np

from portrait_regions_946 import distribution, generate, fields, calibrate, adjusted
from portrait_shared_observation_942 import observe


class TestRegions(unittest.TestCase):
    def setUp(self):
        self.anchor = np.random.default_rng(123).integers(0, 256, (512, 512), np.uint8)
        self.obs = observe(self.anchor, 16, 32)

    def test_exact_and_repeatable(self):
        a, offsets = generate(self.anchor, self.obs, 4)
        self.assertEqual(a.shape, (7, 512, 512))
        np.testing.assert_array_equal(a[0], self.anchor)
        for x in a:
            np.testing.assert_array_equal(observe(x, 16, 32), self.obs)
        b, second = generate(self.anchor, self.obs, 4)
        np.testing.assert_array_equal(a, b)
        np.testing.assert_array_equal(offsets, second)

    def test_masks(self):
        _, masks = fields()
        self.assertTrue(np.all(masks >= 0))
        self.assertTrue(np.all(masks.sum(0) <= 1.000001))
        self.assertFalse(masks[:, :128].any())

    def test_translation_sign(self):
        blocks = np.random.default_rng(23).integers(0, 32, (16, 16), np.uint8)
        y = np.repeat(np.repeat(blocks*8+3, 32, 0), 32, 1)
        anchor = np.roll(y, (6, -4), axis=(0, 1))
        shifts, p = distribution(anchor, blocks)
        np.testing.assert_allclose(p.sum(1), 1)
        np.testing.assert_array_equal(shifts[p.argmax(1)], [[-4, 6]]*4)

    def test_invalid(self):
        for n in (0, 65, True):
            with self.assertRaises(ValueError):
                generate(self.anchor, self.obs, n)
        with self.assertRaises(ValueError):
            generate(self.anchor, self.obs+32)

    def test_robust_bias(self):
        pred = np.zeros((9, 4, 2))
        true = pred+[-2., 7.]
        true[0] = 100
        bias = calibrate(pred, true)
        np.testing.assert_array_equal(bias, [[-2., 4.]]*4)
        y = adjusted(self.anchor, self.obs, bias)
        np.testing.assert_array_equal(observe(y, 16, 32), self.obs)
        with self.assertRaises(ValueError):
            calibrate(pred[:7], true[:7])
