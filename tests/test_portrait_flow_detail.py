import unittest

import numpy as np

from portrait_flow_detail import balance, transported


class ExposureDetailTest(unittest.TestCase):
    def test_exact_replay_and_color(self):
        rng = np.random.default_rng(4)
        raw = rng.integers(0, 256, (512, 512, 3), dtype=np.uint8)
        residuals = rng.normal(0, 100, (4, 512, 512))
        ps = balance(raw, residuals)
        self.assertEqual(ps.dtype, np.uint8)
        diff = ps.astype(int)-raw
        self.assertFalse(np.ptp(diff, axis=3).any())
        a, b, c, d = diff
        self.assertFalse((a+2*b+2*c+d).any())

    def test_feasible_change_near_white(self):
        raw = np.full((512, 512, 3), 247, np.uint8)
        r = np.broadcast_to(np.array([8, -4, -4, 8])[:, None, None], (4, 512, 512))
        np.testing.assert_array_equal(balance(raw, r)[:, 0, 0, 0], [255, 243, 243, 255])
        np.testing.assert_array_equal(balance(255-raw, -r)[:, 0, 0, 0], [0, 12, 12, 0])

    def test_stationary_prior_cancels(self):
        raw = np.full((512, 512, 3), 80, np.uint8)
        prior = raw.copy()
        prior[200:250, 100:200] = 250
        detail = transported(raw, [raw]*4, prior)
        self.assertGreater(detail.max(), 1.)
        np.testing.assert_array_equal(balance(raw, detail), np.stack([raw]*4))

    def test_invalid(self):
        a = np.zeros((512, 512, 3), np.uint8)
        with self.assertRaises(ValueError):
            balance(a, np.full((4, 512, 512), np.nan))
        with self.assertRaises(ValueError):
            transported(a, [a]*3, a)
