import unittest

import numpy as np

from portrait_sweep_941 import (accumulate, apply_detail, candidates, choose, features,
                                fit_detail, fit_motion, velocity_target)


class SweepTest(unittest.TestCase):
    def test_translation_and_reversal(self):
        flow = np.zeros((4, 56, 56, 2), 'f')
        flow[-1] = (6, -3)
        np.testing.assert_allclose(velocity_target(flow), 0.)
        flow[-1, 20:35, 18:32, 1] += 5.
        self.assertGreater(abs(velocity_target(flow)).max(), 1.)
        np.testing.assert_allclose(velocity_target(flow), velocity_target(flow[::-1]))

    def test_shape_checks(self):
        with self.assertRaises(ValueError):
            features(np.zeros((447, 448), np.uint8), 1)
        with self.assertRaises(ValueError):
            velocity_target(np.full((4, 56, 56, 2), np.nan))

    def test_constant_field(self):
        image = np.full((448, 448, 3), 80, np.uint8)
        b, d, ctx = features(image[:, :, 0], 3)
        stats = np.zeros((64, 20, 21))
        accumulate(stats, b, d, np.zeros(b.shape))
        w = fit_detail(stats)
        self.assertEqual(ctx.shape, (56, 56, 32))
        mean, std, weights = fit_motion(ctx[::8, ::8].reshape(-1, 32), np.zeros((49, 4)))
        actual, field = candidates(image, dict(w=w, mean=mean, std=std, weights=weights))
        self.assertEqual(len(actual), 14)
        np.testing.assert_array_equal(field, 0)
        for view in actual:
            np.testing.assert_array_equal(view, image)

    def test_sampling_consistency(self):
        x = np.random.default_rng(941).integers(0, 256, (448, 448), dtype=np.uint8)
        b, d, ctx = features(x, 1)
        other, sparse, coarse = features(x, 3)
        np.testing.assert_array_equal(b[::3, ::3], other)
        np.testing.assert_allclose(d[::3, ::3], sparse)
        np.testing.assert_allclose(ctx, coarse)
        self.assertTrue(np.isfinite(apply_detail(x, b, d, np.ones((64, 20), 'f'))).all())

    def test_reject_duplicates(self):
        f = np.ones(15)
        s = np.ones(15)
        self.assertEqual(choose(f, s, lambda *_: True), [])
        s[:5] = 1.25
        self.assertEqual(choose(f, s, lambda *_: False), [0])
        self.assertEqual(choose(f, s, lambda *_: True), [0, 1])
