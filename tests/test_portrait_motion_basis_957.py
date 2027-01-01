import unittest

import numpy as np

from portrait_motion_basis_957 import basis, field, select, solve


class LocalMotionTests(unittest.TestCase):
    def test_translation_removed(self):
        a = np.ones((6, 4, 512))
        a[:, :, ::2] = np.arange(4)[None, :, None]
        np.testing.assert_array_equal(basis(a), 0.)

    def test_recover_projected_spread(self):
        rng = np.random.default_rng(957)
        design = rng.normal(size=(700, 8))
        v = np.array([2., -1., .5, .2, -.3, 0., .8, .2])
        var = (design@v)**2
        observed = var.copy()
        observed[::40] += 30
        w = solve(design, observed, v[:2])
        self.assertLess(np.mean(np.abs((design@w)**2-var)), .15)

    def test_blank(self):
        f = field(np.full((512, 512, 3), 100, np.uint8), np.ones(4),
                  np.ones((6, 16, 16, 2)))
        np.testing.assert_array_equal(f, 0)

    def test_invalid_inputs(self):
        with self.assertRaises(ValueError):
            solve(np.zeros((80, 8)), np.full(80, -1.), np.zeros(2))
        with self.assertRaises(ValueError):
            basis(np.zeros((3, 4, 511)))

    def test_endpoints(self):
        def different(i, j):
            return abs(i-j) > 1
        self.assertEqual(select(np.ones(5), np.ones(5), different), [2, 4])
        for bad in ([1, 1, .54, 1, 1], [1, 1, 1, 1, .5]):
            self.assertEqual(select(bad, np.ones(5), different), [3])
            self.assertEqual(select(np.ones(5), bad, different), [3])
        self.assertEqual(select(np.ones(5), np.ones(5), lambda i, j: False), [3])