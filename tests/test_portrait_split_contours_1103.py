import unittest
import numpy as np

from portrait_split_contours_1103 import stable_pair, triplets, generate, split, transition


class SplitContours(unittest.TestCase):
    def setUp(self):
        self.raw = np.random.default_rng(8).integers(0, 256, (512, 512, 3), 'uint8')
        self.valid = np.ones((512, 512), 'f')

    def test_clipping(self):
        image = np.array([[[255, 125, 10], [22, 0, 35], [1, 244, 33]]], 'uint8')
        z = split(image, np.full((1, 3), 40.))
        np.testing.assert_array_equal(z[0, 0, :2], image[0, :2])
        np.testing.assert_array_equal(z[0, 0, 2], [2, 245, 34])
        np.testing.assert_array_equal(z[1, 0, 2], [0, 243, 32])

    def test_mean(self):
        for center in (self.raw, 255-self.raw):
            z = generate(self.raw, center, self.valid)
            self.assertEqual(z.shape, (12, 512, 512, 3))
            self.assertTrue(np.all(z[::2].astype(int)+z[1::2] == center.astype(int)*2))
            self.assertTrue(np.any(z != center))

    def test_zero_support(self):
        z = generate(self.raw, self.raw, self.valid*0)
        self.assertTrue(np.all(z == self.raw))

    def test_constant(self):
        a = np.full_like(self.raw, 123)
        self.assertTrue(np.all(generate(a, a, self.valid) == a))

    def test_ramp(self):
        y = np.tile(np.linspace(0, 255, 128, dtype='f'), (128, 1))
        a, t = transition(y, 6.)
        self.assertTrue(np.all((t >= 0) & (t <= 1)))
        self.assertTrue(np.all(a >= 0))

    def test_bad_scale(self):
        for strength in (0., 3., np.nan):
            with self.assertRaises(ValueError):
                generate(self.raw, self.raw, self.valid, strength=strength)

    def test_three_way_exposure(self):
        z = triplets(self.raw, self.valid)
        self.assertEqual(z.shape, (15, 512, 512, 3))
        self.assertEqual(z.dtype, np.uint8)
        sums = z.reshape(5, 3, 512, 512, 3).sum(1)
        self.assertTrue(np.all(sums == self.raw.astype(int)*3))
        self.assertTrue(np.any(z[0] != z[1]))

    def test_three_way_boundary(self):
        x = self.raw.copy()
        x[:, :256, 1] = 255
        self.valid[:, 256:] = 0
        self.assertTrue(np.all(triplets(x, self.valid) == x))

    def test_weakest(self):
        rows = [dict(train=v, eye=.9) for v in (.99, .6, .8, .8)]
        s = dict(rows=rows, links=[[0, 1], [2, 3]], ids=[1])
        self.assertEqual(stable_pair(s), [2, 3])
        s['links'] = []
        self.assertEqual(stable_pair(s), [1])
        s['links'] = [[0, 4]]
        with self.assertRaises(ValueError):
            stable_pair(s)