import unittest

import numpy as np

from portrait_warp_prior import fit, refine, render


class WarpTest(unittest.TestCase):
    def test_known_motion(self):
        y, x = np.indices((512, 512), dtype='f')
        p = np.stack([125+45*np.sin(x/6)+40*np.cos(y/7)]*3, 2).astype('uint8')
        path = np.full((64, 64, 4), [5, -4, 9, 3], 'f')
        obs = np.rint(render(p, path)[1]).astype('uint8')
        f = fit(obs, p, [14, 4])
        np.testing.assert_allclose(np.median(f[8:-8, 8:-8], (0, 1)), [5, -4, 9, 3], atol=.6)
        self.assertLess(np.abs(render(p, f)[1]-obs).mean(), 1.)

    def test_reverse(self):
        p = np.random.default_rng(858).integers(0, 256, (512, 512, 3), dtype='uint8')
        path = np.full((64, 64, 4), [1, 2, 4, 5], 'f')
        a, x = render(p, path)
        path[..., 2:] *= -1
        b, y = render(p, path)
        np.testing.assert_array_equal(a, b[::-1])
        np.testing.assert_array_equal(x, y)

    def test_refine(self):
        p = np.full((512, 512, 3), 185, 'uint8')
        fields = fit(p, p, [0., 0.])
        np.testing.assert_array_equal(fields, 0.)
        np.testing.assert_array_equal(refine(p, p-30, fields, 1.), p)
        with self.assertRaises(ValueError):
            refine(p, p, fields, -1.)
        with self.assertRaises(ValueError):
            fit(p, p, [np.nan, 0.])
