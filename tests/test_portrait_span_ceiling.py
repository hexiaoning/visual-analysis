import unittest

import numpy as np

from portrait_span_ceiling import span_ceiling


class SpanTests(unittest.TestCase):
    def test_signed_mixture_and_missing_direction(self):
        r = np.array([[1, -2, 0], [0, 0, 5], [1, 0, 1]])
        c = np.array([[1, 0, 0], [0, 1, 0], [1, 1, 0]])
        np.testing.assert_allclose(span_ceiling(r, c), [1., 0., 1/np.sqrt(2)], atol=1.e-8)

    def test_matches_least_squares(self):
        rng = np.random.default_rng(22)
        c = rng.normal(size=(16, 127))
        c[5] = c[7]
        r = rng.normal(size=(4, 127))
        projection = c.T@np.linalg.lstsq(c.T, r.T, rcond=None)[0]
        expected = np.linalg.norm(projection, axis=0)/np.linalg.norm(r, axis=1)
        np.testing.assert_allclose(span_ceiling(r, c), expected, atol=1.e-10)

    def test_empty_direction(self):
        self.assertEqual(span_ceiling([[1., 0.]], [[0., 0.]])[0], 0.)
        for x in ([[0., 0.]], [[np.nan, 1.]], [[1.]], []):
            with self.assertRaises(ValueError):
                span_ceiling(x, [[1., 1.]])
