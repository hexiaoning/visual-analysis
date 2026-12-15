import unittest

import numpy as np

from portrait_robust_structure import solve, restore
from portrait_grid_exposure import GridExposure, UNITS


class RobustStructureTests(unittest.TestCase):
    def setUp(self):
        self.fits = np.ones((2, 4, 3))
        self.taps = np.array([[[1, 2, 1]]]*4, dtype=np.int64)*(UNITS//4)
        self.raw = np.full((8, 13, 3), 80, np.uint8)
        self.raw[:, 6:] = 160
        self.raw[:, 5] = 100
        self.raw[:, 6] = 140
        self.lens = GridExposure(self.raw.shape[:2], self.taps)

    def test_sharp_edge_and_replay(self):
        before = self.raw.copy()
        for scale in (1., .25):
            result = solve(self.raw, self.raw, self.lens, scale)
            self.assertGreater(int(result[0, 6, 0])-int(result[0, 5, 0]), 55)
            rms, peak = self.lens.replay(result, self.raw)
            self.assertLessEqual(rms, .0055)
            self.assertLessEqual(peak, .018)
            np.testing.assert_array_equal(result[:, :, 0], result[:, :, 2])
        np.testing.assert_array_equal(before, self.raw)

    def test_single_source_and_uncertain_duplicate(self):
        def render(raw, params):
            np.testing.assert_array_equal(raw, self.raw)
            params.fill(0.)
            return np.stack([raw, raw]), self.taps
        rows, gaps = restore(self.raw, lambda _: self.fits, render, lambda a, b: {}, .19)
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0].route, "robust/1.0")
        self.assertEqual(gaps, {})
        self.assertTrue(np.all(self.fits == 1.))

    def test_no_invented_texture_on_uniform_field(self):
        flat = np.full_like(self.raw, 82)
        np.testing.assert_array_equal(solve(flat, flat, self.lens), flat)

    def test_invalid_inputs(self):
        for scale in (0., -1., np.inf, np.nan, 2.):
            with self.assertRaises(ValueError):
                solve(self.raw, self.raw, self.lens, scale)
        with self.assertRaises(ValueError):
            solve(self.raw, self.raw[:-1], self.lens)
        with self.assertRaises(ValueError):
            solve(self.raw, self.raw, self.lens, steps=0)
