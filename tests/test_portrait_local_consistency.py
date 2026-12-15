import unittest

import numpy as np

from portrait_local_consistency import (adaptive_proposals, band_proposals, color_proposals,
                                        decompose, regional_signals, signal_proposals)


class ConsistencyTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(382)
        self.raw = self.rng.integers(0, 256, (23, 27, 3), dtype=np.uint8)
        self.base = np.full_like(self.raw, 128)
        self.stack = self.rng.normal(120, 5, (8, 2, *self.raw.shape)).astype(np.float32)
        self.mask = self.rng.random((*self.base.shape[:2], 1), dtype=np.float32)
        self.methods = (signal_proposals, band_proposals, adaptive_proposals, color_proposals)

    def test_decomposition_recombines_and_preserves_bgr(self):
        delta = self.stack[0, 0] - self.base
        coarse, fine, color = decompose(delta)
        np.testing.assert_allclose(coarse + fine + color, delta, atol=2.e-6)
        np.testing.assert_allclose(color @ np.array([.114, .587, .299]), 0., atol=3.e-6)
        blue = np.zeros_like(delta)
        blue[..., 0] = 1.
        np.testing.assert_allclose(decompose(blue)[0], .114, atol=1.e-6)

    def test_constant_estimates_do_not_invent_detail(self):
        self.stack.fill(128.)
        for method, n in zip(self.methods, (41, 36, 64, 48), strict=True):
            rows = dict(method(self.base, self.stack, self.base, self.mask))
            self.assertEqual(len(rows), n)
            for out in rows.values():
                np.testing.assert_array_equal(out, self.base)

    def test_no_selection_dependency_on_observed_order(self):
        a, gap, maps = regional_signals(self.raw, self.stack, self.base)
        other, diff, reverse = regional_signals(self.raw, self.stack[::-1], self.base)
        np.testing.assert_allclose(a, other, atol=5.e-5)
        np.testing.assert_allclose(gap, diff, atol=7.e-5)
        for key, signal in maps.items():
            self.assertTrue(np.isfinite(signal).all() and np.max(np.abs(signal)) <= 1)
            np.testing.assert_allclose(signal, reverse[key], atol=.001)

    def test_rejects_malformed_alignment(self):
        for method in self.methods:
            with self.assertRaises(ValueError):
                next(method(self.raw, self.stack, self.base, self.mask+2))
            with self.assertRaises(ValueError):
                next(method(self.raw, self.stack[:2], self.base, self.mask))
        self.stack[0, 0, 0, 0, 0] = np.nan
        with self.assertRaises(ValueError):
            regional_signals(self.raw, self.stack, self.base)
