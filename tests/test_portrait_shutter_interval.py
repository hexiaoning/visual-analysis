import unittest
from unittest.mock import patch

import numpy as np

import portrait_shutter_interval as method
import portrait_shutter_path as shutter


class IntervalTest(unittest.TestCase):
    def setUp(self):
        self.raw = np.full((512, 512, 3), 120, np.uint8)
        self.states = np.zeros((4, 192, 192), np.float32)
        self.rows = [(2, self.raw, {})]
        self.good = dict(mean=.95, min=.88, mid=.86, correlation=.92, moving_mean=.97)

    def test_reverse_consistency(self):
        stack = np.random.default_rng(3).normal(size=self.states.shape).astype('f')*4.
        a = method.sequence(self.raw, stack)
        b = method.sequence(self.raw, stack[::-1])
        for t in (.2, .85, 1.35):
            for x, y in zip(a(t), reversed(b(t))):
                self.assertLessEqual(np.abs(x.astype(float)-y).max(), 1)

    def test_bound_change(self):
        self.states[0] = 1000.
        self.states[3] = -1000.
        for p in method.sequence(self.raw, self.states)(1.45):
            self.assertLessEqual(np.abs(p.astype(float)-self.raw).max(), 85.)

    def test_invalid_states(self):
        for states in (self.states[:3], self.states[:, 1:], self.states+np.nan):
            with self.assertRaises(ValueError):
                method.sequence(self.raw, states)

    def test_stationary_input(self):
        self.assertIs(method.revise(self.raw, self.rows, self.states), self.rows)

    def test_scope(self):
        self.assertTrue(method.target(self.rows))
        self.assertTrue(method.target(self.rows+[(60, self.raw, dict(mean=.65))]))
        for rows in ([], [(191, self.raw, {})], self.rows+[(191, self.raw, {})],
                     self.rows+[(40, self.raw, dict(projection='fine'))], self.rows*3):
            self.assertFalse(method.target(rows))
            self.assertEqual(method.expand(self.raw, rows, None, []), (rows, []))

    def test_independent_support(self):
        for key in self.good:
            weak = dict(self.good, **{key: .4})
            self.assertFalse(method.supported(.7, [self.good, weak], True))
            self.assertFalse(method.supported(.7, [weak, self.good], False))
        self.assertFalse(method.supported(.7, [self.good, None], True))
        self.assertFalse(method.supported(1.1, [self.good]*2, False))
        self.assertFalse(method.supported(1.1, [self.good]*2, True))
        self.assertTrue(method.supported(.9, [self.good]*2, True))
        self.assertFalse(method.supported(.9, [self.good], True))

    def test_preserve_consensus_and_well_supported_endpoints(self):
        for i in (60, 63, 130, 133):
            self.assertFalse(method.target(self.rows+[(i, self.raw, dict(mean=.8))]))

    def test_detailed_input_bypasses_estimate(self):
        raw = np.random.default_rng(1).integers(0, 255, self.raw.shape, np.uint8)
        self.assertIs(method.revise(raw, self.rows, None), self.rows)

    def test_reverse_difference_required(self):
        with patch.object(method.detail, 'different', side_effect=[True, False]):
            self.assertFalse(method.separate(self.raw, self.raw))

    def test_preserve_already_supported_pair(self):
        rows = self.rows+[(60, self.raw, dict(mean=.65))]
        with patch.object(method, 'interval', return_value=(1.25, [self.raw]*4, [self.good]*2)):
            self.assertIs(method.revise(self.raw, rows, self.states), rows)

    def test_shared_integral(self):
        path = [self.raw+d for d in (0, 4, 10, 20)]
        with patch.object(method, 'interval', return_value=(.8, path, [self.good]*2)):
            out = method.revise(self.raw, self.rows, self.states)
        self.assertEqual([i for i, _, _ in out], [200, 203])
        for i, p, m in out:
            self.assertIs(p, path[i-200])
            self.assertEqual(m['spread_factor'], .8)
            np.testing.assert_array_equal(m['exposure'], self.raw+8)

    def test_incompatible_options(self):
        with self.assertRaises(ValueError):
            shutter.resolve(self.raw, None, optical_preview=True, shutter_interval=True)

    def test_fallback(self):
        with patch('portrait_exposure_states.runner', side_effect=[RuntimeError(), (None, ['CPU'])]), \
                patch('portrait_exposure_states.states', return_value=self.states):
            result, hw = method.expand(self.raw, self.rows, None, ['prior'])
        self.assertIs(result, self.rows)
        self.assertEqual(hw, [['prior'], ['CPU']])
