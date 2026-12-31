import unittest

import numpy as np

from portrait_profile_inverse import coherent, profiles, render


class ProfileTest(unittest.TestCase):
    def test_offset_invariance(self):
        x = np.arange(33, dtype='f')[None, :]
        a, s = profiles(x)
        b, t = profiles(x+40)
        np.testing.assert_array_equal(a, b)
        np.testing.assert_array_equal(s, t)
        self.assertEqual(a.shape, (1, 66))
        with self.assertRaises(ValueError):
            profiles(x[:, 1:])

    def test_reverse(self):
        rng = np.random.default_rng(856)
        img = rng.integers(0, 256, (512, 512, 3), dtype='uint8')
        weights = [rng.normal(size=shape).astype('f')*.2 for shape in
                   [(66, 8), 8, (8, 5), 5, (5, 4), 4]]
        a = render(img, [12., -6.], weights)
        b = render(img, [-12., 6.], weights)
        np.testing.assert_allclose(a, b[::-1], atol=1)
        np.testing.assert_array_equal(render(img, [0., 0.], weights)[0], img)
        with self.assertRaises(ValueError):
            render(img, [np.nan, 0.], weights)

    def test_coherent(self):
        raw = np.full((512, 512, 3), 15, 'uint8')
        raw[:, 256:, 2] = 250
        seq = [np.full_like(raw, q) for q in (0, 50, 120, 250)]
        a, b, c, d = coherent(raw, seq)
        np.testing.assert_allclose((a.astype('f')+2.*b+2.*c+d)/6., raw, atol=.51)
        self.assertGreater(d[0, 0, 0], a[0, 0, 0])
        seq = [raw.copy() for _ in range(4)]
        seq[0][200, 200] = 255
        self.assertLess(coherent(raw, seq)[0][200, 200, 0], 20)
