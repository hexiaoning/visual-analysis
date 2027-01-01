import unittest

import numpy as np

from portrait_motion_filter_955 import example, fit, restore


class FilterTest(unittest.TestCase):
    def test_constant(self):
        x = np.full((512, 512, 3), 100, np.uint8)
        refs = np.full((4, 512, 512), 100, np.uint8)
        a, b = example(x, refs)
        self.assertEqual(a.shape, (324, 38))
        np.testing.assert_array_equal(b, np.zeros_like(b))
        pics, v, err = restore(x, fit(a, b))
        self.assertEqual(pics.shape, (5, 512, 512, 3))
        self.assertTrue((pics == 100).all())
        self.assertEqual(err, 0.)

    def test_gain_response(self):
        rng = np.random.default_rng(955)
        x = rng.integers(50, 190, (512, 512, 3), dtype=np.uint8)
        model = fit(rng.normal(size=(400, 38)), np.zeros((400, 4)))
        model['beta'][0] = .5
        pics, _, _ = restore(x, model)
        np.testing.assert_array_equal(pics[0], x)
        difference = np.abs(pics[2:].astype('f')-pics[1]).mean((1, 2, 3))
        self.assertTrue((np.diff(difference) > 0.).all())
        self.assertLessEqual(np.max(np.abs(pics[4].astype('f')-pics[1])), 24)

    def test_bad_samples(self):
        with self.assertRaises(ValueError):
            fit(np.zeros((32, 38)), np.full((32, 4), np.nan))
        with self.assertRaises(ValueError):
            example(None, np.zeros((1, 512, 512), np.uint8))
