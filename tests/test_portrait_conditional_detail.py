import unittest

import numpy as np

from portrait_conditional_detail import agreement, fit, moments, render


class ConditionalDetailTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(17)
        self.x = rng.integers(0, 256, (512, 512, 3), dtype=np.uint8)
        self.y = 255-self.x
        self.mask = np.zeros((512, 512), dtype=np.uint8)
        self.mask[180:380, 100:400] = 1

    def test_concordance(self):
        same_shape = np.full_like(self.x, 127)
        score, rms = agreement([self.x, self.y, same_shape], [self.x], self.mask)
        np.testing.assert_allclose(score[:, 0], 1, atol=1e-5)
        np.testing.assert_allclose(score[:, 1], -1, atol=1e-5)
        np.testing.assert_allclose(rms[:, 1], 1, atol=1e-5)
        self.assertTrue((abs(score[:, 2]) < 1e-5).all())

    def test_permutation_and_finite_fit(self):
        targets = [self.x, self.y, self.x, self.x]
        a = moments(self.x, self.y, targets, self.mask)
        b = moments(self.x, self.y, targets[::-1], self.mask)
        np.testing.assert_allclose(a, b)
        coeff = fit(a)
        self.assertEqual(coeff.shape, (2, 3, 36, 2))
        self.assertTrue(np.isfinite(coeff).all())
        self.assertTrue(np.isfinite(fit(a*0)).all())

    def test_reconstruction(self):
        coeff = np.zeros((2, 3, 36, 2), dtype='f')
        coeff[..., 0] = 1.
        a, b = render(self.x, self.y, coeff)
        for output in (a, b):
            np.testing.assert_array_equal(output, self.x)
        with self.assertRaises(ValueError):
            agreement([self.x], [self.y], self.mask*0)
        with self.assertRaises(ValueError):
            render(self.x, self.y, coeff*np.nan)

    def test_adaptive(self):
        from portrait_conditional_detail import adaptive
        levels = [1., .8, .99, .95, .7]
        output, j, _ = adaptive(self.x, self.x, self.y, lambda x, options: levels)
        self.assertEqual(j, 2)
        np.testing.assert_array_equal(output, np.full_like(self.x, 128))
        with self.assertRaises(ValueError):
            adaptive(self.x, self.x, self.y, lambda x, options: [0, 1])
