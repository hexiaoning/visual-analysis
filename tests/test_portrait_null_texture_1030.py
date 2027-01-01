import unittest

import numpy as np

from portrait_null_texture_1030 import split, project, cancel, propose


class TestNullTexture(unittest.TestCase):
    def test_projection(self):
        x = np.random.default_rng(44).normal(size=(86, 89))
        path = [(0, 0), (8, -4), (-4, 12), (4, 0)]
        w = [.65, .15, .1, .1]
        a, b = split(path, w)
        for p in (a, b):
            self.assertAlmostEqual(sum(t[-1] for t in p), 1)
        original = project(x, [(*p, v) for p, v in zip(path, w)])
        np.testing.assert_allclose(.5*(project(x, a)+project(x, b)), original, atol=1e-10)
        u, v = cancel(x, (a, b))
        np.testing.assert_allclose(project(u, a)+project(v, b), 0, atol=1e-10)

    def test_stationary(self):
        x = np.ones((32, 32))
        u, v = cancel(x, split([], []))
        np.testing.assert_array_equal(u, x)
        np.testing.assert_array_equal(v, -x)

    def test_invalid(self):
        for p, w in [([(65, 2)], [1]), ([(1, 1)], [0]), ([(1, 1)], [np.nan]),
                     ([(1, 1)], [-1]), ([(1, 1)], [.1, .2])]:
            with self.assertRaises(ValueError):
                split(p, w)

    def test_identical(self):
        x = np.random.default_rng(7).integers(0, 256, (512, 512, 3), 'uint8')
        pics, err = propose(x, x, x)
        for y in pics:
            np.testing.assert_array_equal(x, y)
        self.assertEqual(err, 0)

    def test_guard_prior(self):
        from portrait_null_texture_1030 import guard
        a = np.random.default_rng(42).integers(0, 256, (512, 512, 3), 'uint8')
        r = dict(ids=[1], eye=[.85, .92], train=[.92, .92], edge=[1., 1.])
        self.assertEqual(guard(a, [a, a], r, lambda _: .5)['ids'], [0])
        self.assertEqual(guard(a, [a, a], r, lambda _: .1)['ids'], [])