import unittest

import numpy as np

from portrait_motion_rank import MotionRule, calibrate, preserve_detail


class MotionRankingTest(unittest.TestCase):
    def setUp(self):
        self.costs = np.repeat(np.array([[1.], [2.], [3.]]), 4, axis=1)
        self.hits = np.zeros((3, 5, 4), bool)
        self.hits[:2, 3] = True
        self.hits[2, 0] = True
        self.fit = np.ones((3, 5))

    def test_transfer(self):
        rule = calibrate(self.costs, self.hits, self.fit)
        self.assertEqual(rule, MotionRule(3, 2.))
        self.assertEqual(rule.choose([1, 1, 3, 3], self.fit[0]), 3)
        self.assertEqual(rule.choose([2, 2, 2, 3], self.fit[0]), 0)
        self.fit[:, 3] = .74
        self.assertEqual(rule.choose(self.costs[0], self.fit[0]), 0)
        self.assertEqual(calibrate(self.costs, self.hits, self.fit).slot, 0)
        self.assertIsNone(rule.choose(self.costs[0], [0]*5))

    def test_ties_and_no_gain(self):
        self.costs[:] = 2
        self.hits[1] = False
        self.assertEqual(calibrate(self.costs, self.hits, self.fit), MotionRule(0, 0.))
        self.hits[:, 2] = self.hits[:, 3] = True
        self.assertEqual(calibrate(self.costs, self.hits, self.fit), MotionRule(2, 2.))

    def test_validation(self):
        for invalid in (-1, 5, False):
            with self.assertRaises(ValueError):
                MotionRule(invalid, 1.)
        for invalid in (np.nan, -1., np.inf):
            with self.assertRaises(ValueError):
                MotionRule(1, 1.).choose([1, 2, 3, invalid], self.fit[0])
        with self.assertRaises(ValueError):
            calibrate(self.costs, self.hits.astype(int), self.fit)
        with self.assertRaises(ValueError):
            calibrate(self.costs[:0], self.hits[:0], self.fit[:0])

    def test_preserve_high_frequency(self):
        anchor = np.full((512, 512, 3), 64, dtype=np.uint8)
        anchor[:, ::2] = 128
        refined = np.full_like(anchor, 112)
        np.testing.assert_array_equal(preserve_detail(anchor, refined), anchor+16)
        with self.assertRaises(ValueError):
            preserve_detail(anchor, refined[0])
