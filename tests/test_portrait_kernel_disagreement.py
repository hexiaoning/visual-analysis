import unittest

import numpy as np

from portrait_extreme_kernels import proposals as extremes, spread
from portrait_kernel_disagreement import proposals, weak_part


class TransferTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(394)
        self.base = rng.integers(40, 210, (13, 17, 3), dtype=np.uint8)
        self.mask = np.zeros((13, 17, 1), dtype=np.float32)
        self.mask[4:9, 4:11] = 1
        self.pairs = rng.normal(115., 5., (3, 2, *self.base.shape)).astype(np.float32)
        self.kernels = [np.ones((3, 3)), np.ones((1, 1)), np.ones((3, 5))]
        self.args = (self.pairs, 1, self.base, self.mask)

    def test_weak_part_suppresses_measured_signal(self):
        delta = self.pairs[1, 1] - self.pairs[1, 0]
        np.testing.assert_allclose(weak_part(delta, self.kernels[1]), delta/101, atol=2.e-7)
        dc = np.full_like(delta, 101.)
        np.testing.assert_allclose(weak_part(dc, self.kernels[2]), 1., atol=2.e-5)
        delta[:, 1::2] = -1.
        delta[:, ::2] = 1.
        self.assertGreater(weak_part(delta, self.kernels[0]).std(), .05)

    def test_footprint_is_centered_and_scale_invariant(self):
        k = np.array([[0., 1., 0., 3., 0.]])
        self.assertAlmostEqual(spread(k), .75)
        self.assertAlmostEqual(spread(k), spread(4*k.T))
        self.assertAlmostEqual(spread(k), spread(np.pad(k, ((0, 0), (2, 0)))))

    def test_sizes_and_protected_core(self):
        k = self.kernels[1]
        _, center = next(proposals(*self.args, k))
        core = self.mask[..., 0] == 1.
        for mode, size in [('global', 49), ('periphery', 50), ('corners', 64),
                           ('smooth', 128), ('joint', 96)]:
            rows = list(proposals(*self.args, k, mode=mode))
            self.assertEqual(len(rows), size)
            self.assertEqual(len(dict(rows)), size)
            for tag, target in rows:
                self.assertTrue(np.isfinite(target).all())
                if mode != 'global' or tag.endswith('/outside'):
                    np.testing.assert_array_equal(target[core], center[core])

    def test_bidirectional_endpoints_and_repeatability(self):
        self.assertEqual(list(extremes(self.pairs, 0, self.base, self.mask, self.kernels)), [])
        for i, j in ((1, 2), (2, 1)):
            args = (self.pairs, i, self.base, self.mask)
            _, center = next(proposals(*args, self.kernels[i]))
            rows = dict(extremes(*args, self.kernels))
            self.assertEqual(len(rows), 128)
            self.assertEqual(list(rows), [f'{j}/local/{rank}' for rank in range(128)])
            core = self.mask[..., 0] == 1.
            for name, target in extremes(*args, self.kernels):
                np.testing.assert_array_equal(target, rows[name])
                np.testing.assert_array_equal(target[core], center[core])
            self.assertFalse(np.array_equal(*list(rows.values())[:2]))

    def test_bad_psf_and_input(self):
        for k in (np.ones(3), np.ones((2, 3)), np.zeros((3, 3)), np.array([[-1.]]),
                  np.array([[np.nan]])):
            with self.assertRaises(ValueError):
                spread(k)
            with self.assertRaises(ValueError):
                weak_part(self.pairs[0, 0], k)
        with self.assertRaises(ValueError):
            next(proposals(*self.args, self.kernels[0], mode='missing'))
        for method, k in ((proposals, self.kernels[0]), (extremes, self.kernels)):
            for idx, val in [(0, self.pairs[:, :1]), (1, -1), (2, self.base[..., 0]),
                             (3, self.mask+1), (3, self.mask*np.nan)]:
                args = list(self.args)
                args[idx] = val
                with self.assertRaises(ValueError):
                    next(method(*args, k))
