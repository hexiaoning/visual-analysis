import unittest

import cv2
import numpy as np

from portrait_grid_exposure import GridExposure, UNITS, adjust_endpoints, refine_pair


class ExposureTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(402)
        self.raw = self.rng.integers(32, 224, (9, 13, 3), dtype=np.uint8)
        self.taps = np.zeros((4, 3, 5), dtype=np.int64)
        for idx, (y, x) in enumerate(((0, 0), (2, 1), (1, 4), (0, 2))):
            self.taps[idx, y, x] += UNITS//4
            self.taps[idx, 1, 2] += 3*UNITS//4
        self.lens = GridExposure(self.raw.shape[:2], self.taps)

    def test_uneven_field_matches_independent_filters_at_edges(self):
        x = self.raw.astype(np.float64)
        forward = self.lens.forward(x)
        direct = sum(cv2.filter2D(x, -1, k/UNITS, borderType=cv2.BORDER_REFLECT_101)*w[..., None]
                     for k, w in zip(self.taps, self.lens.field, strict=True))
        np.testing.assert_allclose(forward, direct, atol=6.e-4, rtol=0.)
        r = (direct-x)/255.
        np.testing.assert_allclose(self.lens.replay(self.raw, self.raw),
                                   [np.mean(r*r)**.5, abs(r).max()], atol=1.e-12)
        y = self.rng.normal(size=x.shape)
        self.assertAlmostEqual(float(np.vdot(forward, y)), float(np.vdot(x, self.lens.adjoint(y))), 8)

    def test_fixed_kernel_handles_repeated_border_pixels(self):
        k = self.taps[:1]
        small = self.raw[:2, :2].astype(np.float64)
        ref = cv2.filter2D(small, -1, k[0]/UNITS, borderType=cv2.BORDER_REFLECT_101)
        lens = GridExposure((2, 2), k)
        np.testing.assert_array_equal(lens.forward(small), ref)

    def test_replay_rejects_unsupported_endpoints(self):
        lens = GridExposure(self.raw.shape[:2], np.array([[[UNITS]]]))
        pair = np.stack([self.raw-8, self.raw+8])
        self.assertEqual(list(adjust_endpoints(self.raw, pair, lens)), [])
        rows = list(refine_pair(self.raw, pair, lens))
        self.assertEqual(len(rows), 1)
        np.testing.assert_array_equal(rows[0][1], self.raw)
        self.assertEqual(rows[0][2:], (0., 0.))
        pair = np.stack([self.raw, self.raw])
        self.assertEqual(len(list(adjust_endpoints(self.raw, pair, lens))), 1)

    def test_invalid_kernel_and_rgb(self):
        for k in (self.taps[:2], self.taps[:, :2], -self.taps,
                  self.taps.astype(float), self.taps+1):
            with self.assertRaises(ValueError):
                GridExposure(self.raw.shape[:2], k)
        with self.assertRaises(ValueError):
            self.lens.replay(self.raw, self.raw.astype(float))
        with self.assertRaises(ValueError):
            self.lens.forward(self.raw[:1])
