import unittest

import numpy as np

from portrait_latent_extrema import balance, split_exposure, steer, select_pair


class ExtremaTests(unittest.TestCase):
    def setUp(self):
        self.image = np.full((512, 512, 3), 95, dtype=np.uint8)
        self.image[210:240, 150:350] = (30, 0, 255)
        self.image[315:349, 210:310] = 201

    def test_split(self):
        x = self.image
        a, b = split_exposure(x)
        np.testing.assert_array_equal(a.astype(int)+b, 2*x.astype(int))
        np.testing.assert_array_equal(a[:64], x[:64])
        self.assertGreater(np.count_nonzero(a != b), 100)
        with self.assertRaises(ValueError):
            split_exposure(x, 0)

    def test_balance(self):
        rng = np.random.default_rng(22)
        a, b = rng.integers(0, 256, (2, 512, 512, 3), dtype=np.uint8)
        p, q = balance(self.image, a, b, 0)
        np.testing.assert_array_equal(p.astype(int)+q, 2*self.image.astype(int))
        for s in (0, 2, 5):
            u, v = balance(self.image, a, b, s)
            w, z = balance(self.image, b, a, s)
            np.testing.assert_array_equal(u, z)
            np.testing.assert_array_equal(v, w)
            self.assertTrue(np.all((u > v) <= (a > b)))
        with self.assertRaises(ValueError):
            balance(self.image, a, b, np.nan)

    def test_steering(self):
        center = tuple(np.full(5, j, dtype='f') for j in range(15))
        high = tuple(x+1 for x in center)
        low = tuple(x-1 for x in center)
        pos = steer(center, high, low, 2)
        neg = steer(center, high, low, -2)
        np.testing.assert_array_equal(np.add(pos, neg), 2*np.array(center))
        np.testing.assert_array_equal(pos[:11], np.array(center[:11])+2)
        np.testing.assert_array_equal(pos[11:], center[11:])
        with self.assertRaises(ValueError):
            steer(center, high, low, 5)

    def test_selection_requires_consistent_details(self):
        fit = np.ones(10)
        q = np.arange(10)/10
        d = np.zeros(10)
        e = np.ones(10)
        flags = [True]*4
        self.assertEqual(select_pair(fit, q, d, e, flags), [8, 9])
        d[9] = .3
        self.assertEqual(select_pair(fit, q, d, e, flags), [6, 7])
        e[7] = 2.
        self.assertEqual(select_pair(fit, q, d, e, flags), [4, 5])
        flags[0] = False
        self.assertEqual(select_pair(fit, q, d, e, flags), [8])
        self.assertEqual(select_pair(fit*.5, q, d, e, flags), [])
        with self.assertRaises(ValueError):
            select_pair(fit, q, d, e, flags, np.nan)
