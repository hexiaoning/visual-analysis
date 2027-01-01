import unittest
import numpy as np

from portrait_rank_transport_1009 import quantiles, refine, merge


class TransportTests(unittest.TestCase):
    def test_ties_and_borders(self):
        rng = np.random.default_rng(70)
        a = rng.integers(-3, 4, (59, 74)).astype('f')
        np.testing.assert_array_equal(quantiles(a, a), a)
        flat = np.zeros_like(a)
        np.testing.assert_allclose(quantiles(flat, a), flat, atol=1.e-6)
        scaled = quantiles(a, 2*a)
        self.assertGreater(scaled.std(), 1.9*a.std())
        self.assertGreater(np.corrcoef(a.ravel(), scaled.ravel())[0, 1], .99)

    def test_bad_inputs(self):
        p = np.ones((64, 64))
        for q in [p[:-1], p*np.inf]:
            with self.assertRaises(ValueError):
                quantiles(p, q)
        with self.assertRaises(ValueError):
            quantiles(p, p, 9)
        with self.assertRaises(ValueError):
            refine(p, p, .5)

    def test_constant(self):
        a = np.full((512, 512, 3), 140, np.uint8)
        np.testing.assert_array_equal(refine(a, a, .5), a)
        with self.assertRaises(ValueError):
            refine(a, a, 1.5)

    def test_merge_respects_eligibility_and_source(self):
        rng = np.random.default_rng(9)
        im = rng.integers(0, 256, (512, 512, 3), np.uint8)
        p = [[185, 220], [320, 220], [256, 275], [210, 329], [300, 329]]
        ids, scores = merge(im, [im]*8, p, [False, False, True, False]*2)
        self.assertEqual(ids, [2])
        np.testing.assert_allclose(scores, 1., atol=.0001)
        self.assertEqual(merge(im, [im]*8, p, [False]*8)[0], [])
        with self.assertRaises(ValueError):
            merge(im, [im]*7, p, [True]*7)