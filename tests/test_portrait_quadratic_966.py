import unittest

import numpy as np

from portrait_quadratic_966 import gram, coefficients


class QuadraticTests(unittest.TestCase):
    def test_linear_combination(self):
        rng = np.random.default_rng(966)
        planes = rng.standard_normal((12, 512, 512), dtype='f')
        refs = np.stack([planes[0]+planes[j] for j in range(1, 5)])
        matrices = gram(planes, refs)
        w = np.eye(16)[:4]*0.
        w[:, 0] = 1.
        w[:, 1:5] = np.eye(4)
        w[:, 12:] = -np.eye(4)
        np.testing.assert_allclose(w@matrices@w.T, 0., atol=.0002)

    def test_reject_mismatch(self):
        with self.assertRaises(ValueError):
            gram(np.zeros(5), np.zeros(3))

    def test_bounds(self):
        p = dict(mean=np.zeros(14), scale=np.ones(14), limits=np.ones(11),
                 weight=np.ones((14, 4, 11)), bias=np.zeros((4, 11)))
        self.assertTrue((abs(coefficients(np.ones(14)*100, p)) <= 1.).all())
        np.testing.assert_array_equal(coefficients(np.zeros(14), p), 0.)