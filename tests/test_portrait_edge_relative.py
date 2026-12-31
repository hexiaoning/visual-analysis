import unittest

import numpy as np

from portrait_edge_relative import fit, moments, render, screen_branch


class EdgeRelativeTests(unittest.TestCase):
    def test_zero_detail(self):
        p = np.full((512, 512, 3), 118, dtype=np.uint8)
        support = np.zeros(p.shape[:2], dtype=bool)
        support[50:110, 40:200] = True
        weights = fit(moments(p, [p]*4, support))
        self.assertTrue(np.isfinite(weights).all())
        for item in render(p, weights):
            np.testing.assert_array_equal(item, p)
        with self.assertRaises(ValueError):
            moments(p, [p]*4, support & False)
        with self.assertRaises(ValueError):
            render(p, weights*np.nan)

    def test_lattice(self):
        y, x = np.indices((512, 512))
        raw = np.repeat((80+x//6)[..., None], 3, 2).astype('uint8')
        noisy = np.rint(raw+14*np.cos(2*np.pi*(x+.2*y)/4)[..., None]).astype('uint8')
        copy = noisy.copy()
        cleaned, score = screen_branch(noisy)
        self.assertGreater(score, 1.65)
        np.testing.assert_array_equal(copy, noisy)
        def error(image):
            return np.mean((image.astype(float)-raw)**2)
        self.assertLess(error(cleaned), .25*error(noisy))
        plain = np.full_like(raw, 78)
        np.testing.assert_array_equal(screen_branch(plain)[0], plain)
