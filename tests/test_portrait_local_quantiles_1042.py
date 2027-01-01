import unittest

import numpy as np

from portrait_local_quantiles_1042 import (
    design, fit, fold, generate, ordered_targets, patches, refine, statistics,
)


class PatchDetail(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(1042)
        self.crop = np.full((512, 512, 3), 100, np.uint8)

    def test_overlap(self):
        x = self.rng.normal(size=(512, 512)).astype('f')
        np.testing.assert_allclose(fold(patches(x)), x, atol=1e-6)

    def test_order_and_coherence(self):
        a = self.rng.normal(size=(9, 16)).astype('f')
        b = self.rng.normal(size=a.shape).astype('f')
        ref = self.rng.normal(size=(4, *a.shape)).astype('f')
        y = ordered_targets(ref, a, b)
        np.testing.assert_allclose(y, ordered_targets(ref[::-1], a, b), atol=1e-6)
        for i in range(len(y)):
            for patch in y[i, 1:]:
                self.assertTrue(any(np.array_equal(patch, r[i]) for r in ref))

    def test_flat_ties(self):
        x = np.zeros((2, 3), 'f')
        ref = self.rng.normal(size=(4, *x.shape)).astype('f')
        y = ordered_targets(ref, x, x)
        for k in range(5):
            np.testing.assert_allclose(y[:, k], ref.mean(0), atol=1e-6)

    def test_no_structure(self):
        valid = np.ones((512, 512), 'f')
        s = statistics(self.crop, self.crop, [self.crop]*4, valid)
        weights = fit([s, s])
        frames = generate(self.crop, self.crop, weights)
        np.testing.assert_array_equal(frames, np.stack([self.crop]*6))

    def test_invalid(self):
        with self.assertRaises(ValueError):
            fit([])
        with self.assertRaises(ValueError):
            generate(self.crop, self.crop, np.zeros((1, 1)))
        with self.assertRaises(ValueError):
            design(self.crop, self.crop.astype('f'))
        with self.assertRaises(ValueError):
            statistics(self.crop, self.crop, [self.crop]*4, np.zeros((512, 512)))


    def test_refine_constant_and_equal(self):
        x = self.rng.integers(0, 256, self.crop.shape, dtype=np.uint8)
        result = refine(x, x)
        self.assertFalse(np.shares_memory(result, x))
        np.testing.assert_array_equal(result, x)
        np.testing.assert_array_equal(refine(self.crop, self.crop+20), self.crop+20)
        with self.assertRaises(ValueError):
            refine(self.crop, x[::2])

    def test_refine_agreeing_edges(self):
        x = self.crop.copy()
        x[:, ::4] += 80
        y = self.crop.copy()
        y[:, ::4] += 30
        output = refine(x, y)
        self.assertGreater(output.std(), y.std())
        self.assertEqual(output.dtype, np.uint8)