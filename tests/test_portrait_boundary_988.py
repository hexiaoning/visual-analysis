import unittest

import numpy as np

from portrait_boundary_988 import pairing, fuse
from portrait_boundary_eval_988 import edges, overlap


class TestBoundary(unittest.TestCase):
    def test_reordered_faces(self):
        x = np.random.default_rng(4).normal(size=(5, 512, 512)).astype('f')
        x[0] = 0
        y = x[[0, 3, 1, 4, 2]]
        self.assertEqual(pairing(x, y), [0, 2, 4, 1, 3])
        self.assertTrue(np.allclose(fuse(x, y)[0], fuse(x, x)[0]))

    def test_no_double_brightness(self):
        x = np.ones((5, 512, 512), 'f')
        result, order = fuse(x, x*8.)
        np.testing.assert_allclose(result, x, atol=1.e-5)
        self.assertEqual(order, list(range(5)))
        with self.assertRaises(ValueError):
            fuse(x, x[:3])

    def test_polarity(self):
        x = np.zeros((512, 512, 3), np.uint8)
        x[:, 256:] = 200
        mask = np.ones(x.shape[:2], bool)
        ref = edges(x, mask)
        self.assertEqual(overlap(ref, ref), (1., 1.))
        self.assertEqual(overlap(ref, -ref), (0., 0.))
        self.assertEqual(overlap(ref, np.roll(ref, 2, axis=1)), (1., 1.))
        self.assertEqual(overlap(ref, np.roll(ref, 32, axis=1)), (0., 0.))