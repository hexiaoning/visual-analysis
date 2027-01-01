import unittest

import numpy as np

from portrait_shared_observation_942 import observe
from portrait_texture_943 import detail_preserving_views, render, retain_anchor, select


class TextureTest(unittest.TestCase):
    def test_roundtrip(self):
        rng = np.random.default_rng(943)
        learned = rng.normal(120, 35, (9, 128, 128)).astype('f')
        priors = rng.integers(0, 256, (3, 512, 512), dtype=np.uint8)
        for n, levels in ((16, 32), (32, 256)):
            obs = observe(priors[0], n, levels)
            views = render(obs, levels, learned, priors)
            self.assertEqual(views.shape, (10, 512, 512))
            for v in views:
                np.testing.assert_array_equal(observe(v, n, levels), obs)

    def test_selection(self):
        sharp = np.ones(14)
        fit = np.ones(14)
        fit[1] = .4
        fit[2] = .91
        sharp[3] = .6
        self.assertEqual(select(fit, sharp, lambda *_: False), [5])
        self.assertEqual(select(fit, sharp, lambda *_: True), [*range(5, 14), 2])
        self.assertEqual(select(fit*0, sharp, lambda *_: True), [])

    def test_shape(self):
        with self.assertRaises(ValueError):
            render(None, 0, np.zeros((1, 128, 128)), None)

    def test_bright_details_and_anchor(self):
        rng = np.random.default_rng(9)
        a = rng.integers(0, 256, (14, 512, 512), dtype=np.uint8)
        obs = observe(a[1], 32, 256)
        y = detail_preserving_views(obs, 256, a)
        np.testing.assert_array_equal(y[:5], a[:5])
        for q in y[5:]:
            np.testing.assert_array_equal(observe(q, 32, 256), obs)
        self.assertEqual(retain_anchor(np.ones(14), np.ones(14), lambda *_: False), [1])
        self.assertEqual(retain_anchor(np.zeros(14), np.zeros(14), lambda *_: True), [])
