import unittest

import numpy as np

from portrait_local_teacher_1020 import fields, observations, teacher


class LocalTeacher(unittest.TestCase):
    def test_flow(self):
        y = np.random.default_rng(17).normal(size=(4, 64, 64)).astype('f')
        a, b, c = fields(y)
        y[2:] *= -1.
        i, j, k = fields(y)
        for u, v in [(a, i), (b, k), (c, j)]:
            np.testing.assert_array_equal(u, v)
            self.assertLess(np.hypot(*[np.linalg.norm(np.diff(u, axis=d), axis=2).max()
                                       for d in (0, 1)]), .851)
            self.assertFalse(u[:80].any())
        with self.assertRaises(ValueError):
            fields(y[1:])

    def test_features(self):
        x = np.full((512, 512, 3), 50, dtype='uint8')
        z = observations(x, x)
        self.assertEqual(z.shape, (56, 64, 64))
        self.assertTrue(np.isfinite(z).all())
        self.assertEqual(teacher(x, x).shape, (64, 64, 2))
        with self.assertRaises(ValueError):
            observations(x[1:], x)

    def test_veto(self):
        from portrait_aligned_novelty_1020 import novelty, prune
        rng = np.random.default_rng(1020)
        x, y = rng.integers(0, 256, (2, 512, 512, 3), dtype='uint8')
        np.testing.assert_array_equal(novelty(x, y), novelty(y, x))
        self.assertEqual(prune([x, x.copy(), y], [1, 0]), [1])
        self.assertEqual(prune([x, y], []), [])
        with self.assertRaises(ValueError):
            prune([x], [1])

    def test_refine(self):
        from portrait_local_teacher_1020 import refine
        img = np.zeros((512, 512, 3), dtype='uint8')
        self.assertEqual(refine(img, [], [], None, None), ([], dict(ids=[])))
        _, meta = refine(img, [img, img.copy()], [0, 1], None, None)
        self.assertEqual(meta['ids'], [0])
        with self.assertRaises(ValueError):
            refine(img, [img], [-1], None, None)