import unittest
import numpy as np
from portrait_decoder_agreement_1108 import protect, joint_support, corroborated, fuse, gradient, solve, local_scores, select


class DecoderAgreement(unittest.TestCase):
    def test_reconstruction(self):
        a = np.random.default_rng(12).uniform(0, 255, (74, 92)).astype('f')
        g = gradient(a)
        copy = g.copy()
        np.testing.assert_allclose(solve(a, g), a, atol=.001)
        np.testing.assert_array_equal(g, copy)

    def test_constant_anchor(self):
        a = np.full((64, 64), 124., 'f')
        np.testing.assert_allclose(solve(a, gradient(a)), a, atol=.001)

    def test_unsupported(self):
        raw = np.random.default_rng(3).integers(0, 256, (512, 512, 3), 'uint8')
        views = np.stack([255-raw]*4)
        mask = np.zeros((512, 512), 'f')
        out = fuse(raw, views, mask)
        self.assertTrue(np.all(out == raw))
        self.assertTrue(np.all(local_scores(raw, raw, mask) == 0.))
        self.assertTrue(np.all(local_scores(raw, raw, 1.-mask) > .99))

    def test_decoder_swap(self):
        rng = np.random.default_rng(4)
        z = rng.integers(0, 256, (5, 512, 512, 3), 'uint8')
        a = fuse(z[0], z[1:], np.ones((512, 512)))
        b = fuse(z[0], z[[3, 4, 1, 2]], np.ones((512, 512)))
        np.testing.assert_array_equal(a, b[[2, 3, 0, 1]])

    def test_one_per_source(self):
        row = dict(clear=True, detector=.9, eye=.9, train=.9)
        b = dict(rows=[row]*5, links=[[0, 4], [0, 1], [1, 4]])
        q = np.ones((5, 4))
        q[0, 0] = .4
        self.assertEqual(select(b, q), [1, 4])
        with self.assertRaises(ValueError):
            select(b, q[:, :3])

    def test_invalid(self):
        x = np.ones((16, 16))
        with self.assertRaises(ValueError):
            solve(x, gradient(x), 0.)
        with self.assertRaises(ValueError):
            solve(x, gradient(x)*np.nan)

    def test_cross(self):
        raw = np.random.default_rng(3).integers(0, 256, (512, 512, 3), 'uint8')
        other = 255-raw
        views = np.stack([raw, raw, other, other])
        score = joint_support(views, np.ones((512, 512)))
        self.assertTrue(np.all(score < -.99))
        with self.assertRaises(ValueError):
            joint_support(views[:3], np.ones((512, 512)))

    def test_rank(self):
        b = dict(rows=[dict(clear=True, detector=.9, eye=.92, train=.91)]*2, links=[])
        support = np.array([[.8, .6, .5, .6], [.1, .1, .1, .1]])
        self.assertEqual(corroborated(b, np.ones((2, 4)), support), [0])


    def test_local_floor(self):
        row = dict(clear=True, detector=.9, eye=.92, train=.91)
        b = dict(rows=[row]*4, links=[])
        strength = np.ones((4, 4))
        strength[2, 2] = .1
        scores = np.full((4, 4), .5)
        scores[2] = 1
        scores[0] = .8
        self.assertEqual(protect(b, scores, strength), [0])
        self.assertTrue(row['clear'])
        with self.assertRaises(ValueError):
            protect(b, scores, strength[:, :3])