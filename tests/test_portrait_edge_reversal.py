import unittest

import numpy as np

from portrait_edge_reversal import gradients, transpose, edge_solution, proposals, restore
from portrait_grid_exposure import GridExposure, UNITS


class EdgeReversalTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(724)
        self.fits = np.ones((2, 4, 3))
        self.taps = np.array([[[1, 2, 1]]]*4, dtype=np.int64)*(UNITS//4)
        self.raw = np.full((8, 13, 3), 80, np.uint8)
        self.raw[:, 6:] = 160
        self.raw[:, 5] = 100
        self.raw[:, 6] = 140
        self.lens = GridExposure(self.raw.shape[:2], self.taps)

    def test_adjoint_including_last_column_and_row(self):
        frame = self.rng.normal(size=self.raw.shape)
        test = self.rng.normal(size=(2, *frame.shape))
        self.assertAlmostEqual(np.vdot(gradients(frame), test), np.vdot(frame, transpose(test)))

    def test_step_recovery_and_exact_replay(self):
        before = self.raw.copy()
        photo = edge_solution(self.raw, self.raw, self.lens)
        np.testing.assert_array_equal(before, self.raw)
        self.assertGreater(int(photo[0, 6, 0])-int(photo[0, 5, 0]), 60)
        rms, peak = self.lens.replay(photo, self.raw)
        self.assertLessEqual(rms, .0055)
        self.assertLessEqual(peak, .018)
        self.assertEqual(photo.dtype, np.uint8)

    def test_fixed_point_and_no_duplicate_candidates(self):
        identity = np.full((4, 1, 1), UNITS, np.int64)
        constant = np.full_like(self.raw, 89)
        def render(image, params):
            return np.stack([image, image]), identity
        self.assertEqual(proposals(constant, lambda _: self.fits, render), [])

    def test_portfolio_respects_directional_comparison(self):
        renders = []
        def render(raw, params):
            renders.append(1)
            params.fill(2.)
            return np.stack([raw, raw]), self.taps
        results, _ = restore(self.raw, lambda _: self.fits, render, lambda x, y: {}, .19)
        self.assertEqual(len(results), 1)
        self.assertEqual(results[0].route, 'colour')
        self.assertEqual(len(renders), 1)
        np.testing.assert_array_equal(self.fits, 1.)
        np.testing.assert_array_equal(results[0].pixels, edge_solution(
            self.raw, self.raw, self.lens, ridge=.00006, penalty=.00035, chroma=.012))

    def test_flat_regions_and_unobserved_colours(self):
        raw = np.full_like(self.raw, 121)
        anchor = self.rng.uniform(10, 246, raw.shape)
        photo = edge_solution(raw, anchor, self.lens, penalty=.03)
        self.assertLess(np.std(photo), np.std(anchor)*.1)

    def test_colour_penalty_limits_unobserved_colour_in_flat_areas(self):
        raw = np.full_like(self.raw, 128)
        anchor = np.float32(raw)
        anchor[:, ::2, 0] += 45
        anchor[:, ::2, 2] -= 45
        anchor[:, 1::2, 0] -= 45
        anchor[:, 1::2, 2] += 45
        neutral = edge_solution(raw, anchor, self.lens, chroma=.012)
        unregularized = edge_solution(raw, anchor, self.lens)
        self.assertLess(neutral.std(), unregularized.std())
        self.assertTrue(np.all(neutral[:, :, 1] == 128))

    def test_invalid_inputs(self):
        for kw in (dict(steps=-1), dict(ridge=-.2), dict(penalty=np.inf), dict(chroma=-.1)):
            with self.assertRaises(ValueError):
                edge_solution(self.raw, self.raw, self.lens, **kw)
        for anchor in (self.raw[1:], self.raw*1.e5, np.full(self.raw.shape, np.nan)):
            with self.assertRaises(ValueError):
                edge_solution(self.raw, anchor, self.lens)
        with self.assertRaises(ValueError):
            proposals(self.raw, lambda _: np.zeros_like(self.fits), None)
        with self.assertRaises(ValueError):
            proposals(self.raw, lambda _: self.fits, lambda *args: (self.raw, self.taps))
