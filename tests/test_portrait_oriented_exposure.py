import unittest

import numpy as np

from portrait_oriented_exposure import labels, moments, orientation, proposals, solve


class OrientedTests(unittest.TestCase):
    def setUp(self):
        self.gray = np.random.default_rng(878).normal(127, 22, (192, 192)).astype('f')
        self.frames = np.stack([np.roll(self.gray, dx, 1) for dx in [-2, -1, 1, 2]])

    def test_frame_order_and_flat_ties(self):
        order = [3, 0, 2, 1]
        a = labels(self.gray, self.frames)
        np.testing.assert_allclose(a[:, order], labels(self.gray, self.frames[order]))
        np.testing.assert_allclose(a.sum(1), 1.)
        np.testing.assert_allclose(labels(self.gray, np.repeat(self.frames[:1], 4, 0)), .25)

    def test_undirected_edges(self):
        y, x = np.indices((192, 192), dtype='f')
        for signal, kind in [(x*5, 0), (-x*5, 0), (y*5, 4), (x*0, 8)]:
            np.testing.assert_array_equal(orientation(signal)[10:-10, 10:-10], kind)

    def test_shared_fit_and_constant_image(self):
        g, c = moments(self.gray, self.frames)
        w = solve(g, c, .03, 1.)
        for part in w:
            np.testing.assert_allclose(w[0], part)
        x = np.full((512, 512, 3), 110, np.uint8)
        ps = list(proposals(x, x, w))
        self.assertEqual(len(ps), 9)
        for p in ps:
            np.testing.assert_array_equal(p, x)
        with self.assertRaises(ValueError):
            solve(g, c, 0, 1.)
        with self.assertRaises(ValueError):
            list(proposals(x, x, w*np.nan))

    def test_preview_shift_and_order(self):
        from portrait_oriented_exposure import preview_difference
        a = np.random.default_rng(10).integers(0, 256, (144, 144, 3), dtype=np.uint8)
        b = np.roll(a, (2, -3), axis=(0, 1))
        self.assertAlmostEqual(preview_difference(a, b), 0.)
        c = np.flip(a, axis=1).copy()
        self.assertAlmostEqual(preview_difference(a, c), preview_difference(c, a))
        self.assertGreater(preview_difference(a, c), 1.)
