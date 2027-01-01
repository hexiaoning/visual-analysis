import unittest

import numpy as np

from portrait_conditional_spread import adjust, split_adjust, features, observations, spread


class SpreadTests(unittest.TestCase):
    def test_fit_dimensions_and_symmetry(self):
        a = np.random.default_rng(45).uniform(40, 150, (5, 96, 96)).astype('f')
        x, y = observations(a)
        self.assertEqual(x.shape, (len(y), 10))
        self.assertTrue(np.isfinite(x).all())
        np.testing.assert_allclose(spread(a[1:]), spread(a[:0:-1]), rtol=1.e-5)
        views, gain = adjust(a[0], a, np.ones(10))
        self.assertTrue(gain.min() >= .649 and gain.max() <= 3.001)
        np.testing.assert_allclose(views.mean(0), a[0], atol=.0001)

    def test_broad_variation(self):
        y, x = np.indices((64, 64), dtype='f')
        a = np.stack([x+y+t for t in (0., 1., -1., 2., -2.)])
        w = np.zeros(10, dtype='f')
        v = w.copy()
        v[0] = 5.
        out = split_adjust(a[0], a, w, v)
        np.testing.assert_allclose(out.mean(0), a[0], atol=.0001)
        self.assertGreater(out.std(0).mean(), a[1:].std(0).mean())

    def test_constant(self):
        a = np.full((5, 64, 64), 127., dtype='f')
        np.testing.assert_array_equal(adjust(a[0], a, np.ones(10))[0], a[1:])
        with self.assertRaises(ValueError):
            features(a)
