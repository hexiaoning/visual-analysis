import unittest

import numpy as np

from portrait_common_aperture import fit_common
from portrait_constrained_pair import _excess, bounded_pair
from portrait_grid_exposure import GridExposure, UNITS


class PairSolverTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(406)
        self.photo = rng.integers(30, 225, (15, 19, 3), dtype=np.uint8)
        self.k = np.zeros((4, 3, 3), np.int64)
        self.k[:, 1, 1] = UNITS
        self.lens = GridExposure(self.photo.shape[:2], self.k)

    def test_sensor_ball_and_box_projection(self):
        err = np.array([100., -.7, 1., 2., 3., .3])
        projected = err-_excess(err, 1., 1.8)
        self.assertLessEqual(np.mean(projected**2), 1.)
        self.assertGreater(np.mean(projected**2), .999)
        self.assertAlmostEqual(abs(projected).max(), 1.8)
        ratios = projected[1:]/err[1:]
        np.testing.assert_allclose(ratios, ratios[0])
        np.testing.assert_array_equal(_excess(err, 100., 101.), np.zeros_like(err))

    def test_feasible_heads_are_not_reoptimized(self):
        pair = np.stack((self.photo-1, self.photo+1))
        result = list(bounded_pair(self.photo, pair, self.lens))
        self.assertEqual(len(result), 2)
        for i, step, pic, rms, peak in result:
            self.assertEqual(step, 0)
            np.testing.assert_array_equal(pic, pair[i])
            self.assertAlmostEqual(rms, 1/255)
            self.assertAlmostEqual(peak, 1/255)

    def test_failed_head_and_duplicate_handling(self):
        bad = self.photo+25
        pair = np.stack((bad, bad))
        self.assertFalse(list(bounded_pair(self.photo, pair, self.lens, steps=0)))
        rows = list(bounded_pair(self.photo, pair, self.lens))
        self.assertEqual(len(rows), 1)
        _, step, frame, rms, peak = rows[0]
        self.assertGreater(step, 0)
        self.assertEqual((rms, peak), self.lens.replay(frame, self.photo))
        self.assertLessEqual(rms, .0055)
        self.assertLessEqual(peak, .018)

    def test_fitted_shutter_is_shared_and_bounded(self):
        pair = np.stack((self.photo-3, self.photo+3))
        target = np.rint(.875*self.photo+.125*np.pad(self.photo, ((0, 0), (1, 0),
                             (0, 0)), mode='reflect')[:, :-1]).astype(np.uint8)
        new = fit_common(target, pair, self.k)
        np.testing.assert_array_equal(new, fit_common(target, pair[::-1], self.k))
        self.assertTrue(np.all(new >= .75*self.k))
        np.testing.assert_array_equal(new.sum(axis=(1, 2)), np.full(4, UNITS))
        after = GridExposure(target.shape[:2], new).replay(self.photo, target)
        self.assertLess(after[0], .15*self.lens.replay(self.photo, target)[0])

    def test_zero_residual_is_fixed(self):
        pair = np.stack((self.photo-1, self.photo+1))
        np.testing.assert_array_equal(fit_common(self.photo, pair, self.k), self.k)

    def test_invalid_data(self):
        pair = np.stack((self.photo, self.photo))
        for opts in (dict(coupling=1.1), dict(steps=-1), dict(rms=.03), dict(peak=np.nan)):
            with self.assertRaises(ValueError):
                next(bounded_pair(self.photo, pair, self.lens, **opts))
        for opts in (dict(movable=.6), dict(steps=0)):
            with self.assertRaises(ValueError):
                fit_common(self.photo, pair, self.k, **opts)
        with self.assertRaises(ValueError):
            fit_common(self.photo, pair, self.k[:1])
        with self.assertRaises(ValueError):
            next(bounded_pair(self.photo, pair[1], self.lens))
