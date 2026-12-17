import unittest
from unittest.mock import Mock, patch

import numpy as np

import portrait_exposure_states as temporal
import portrait_motion_consensus as consensus
import portrait_shutter_path as shutter


class MotionConsensusTests(unittest.TestCase):
    def setUp(self):
        self.raw = np.full((512, 512, 3), 100, np.uint8)
        self.rows = [(2, self.raw, {})]
        self.path = [self.raw+v for v in (0, 10, 20, 30)]

    def test_joint_reversal_preserves_entire_trajectory(self):
        v = np.array([.1, .2, .8, .9], np.float32)[:, None, None]*np.ones((192, 192), np.float32)
        stack = np.stack([v, v[::-1], v*.25, v*.5])
        np.testing.assert_allclose(consensus.agreement(stack), v)
        stack[0, 0, 0, 0] = np.nan
        with self.assertRaises(ValueError):
            consensus.agreement(stack)

    def test_stationary_suppresses_alternative(self):
        fn = Mock(side_effect=lambda x: np.stack([x]*4))
        primary, other = consensus.branches(self.raw, fn)
        self.assertIsNone(other)
        self.assertEqual(len(primary), 4)
        self.assertEqual(fn.call_count, 4)

    def test_original_predictions_identical_with_no_extra_inference(self):
        def result(x):
            return np.stack([x, x+.02, x+.04, x+.08])

        fn = Mock(side_effect=result)
        original, alternative = consensus.branches(self.raw, fn)
        self.assertEqual(fn.call_count, 4)
        self.assertEqual(len(alternative), 4)
        np.testing.assert_array_equal(original, shutter.proposals(self.raw, result))

    def test_empty_full_duplicate_and_bad_input(self):
        with patch.object(consensus.detail, 'assess') as assess:
            self.assertEqual(consensus.supplement(self.raw, self.path, []), [])
            self.assertEqual(consensus.supplement(self.raw, self.path, self.rows*4), self.rows*4)
            self.assertEqual(consensus.supplement(self.raw, [self.raw]*4, self.rows), self.rows)
            with self.assertRaises(ValueError):
                consensus.supplement(self.raw, self.path[:3], self.rows)
            assess.assert_not_called()

    def test_both_orders_and_shutter_required(self):
        with patch.object(consensus.detail, 'different', side_effect=[True, False]*12), \
                patch.object(consensus.detail, 'assess') as assess:
            self.assertEqual(consensus.supplement(self.raw, self.path, self.rows), self.rows)
            assess.assert_not_called()
        with patch.object(consensus.detail, 'different', return_value=True), \
                patch.object(consensus.detail, 'assess', return_value=None):
            self.assertEqual(consensus.supplement(self.raw, self.path, self.rows), self.rows)

    def test_first_supported_extent_keeps_primary_and_replay(self):
        with patch.object(consensus.detail, 'different', return_value=True), \
                patch.object(consensus.detail, 'assess', side_effect=[None, {}, {}]):
            rows = consensus.supplement(self.raw, self.path, self.rows)
        self.assertEqual(len(self.rows), 1)
        self.assertIs(rows[0], self.rows[0])
        self.assertEqual([i for i, _, _ in rows], [2, 130, 133])
        self.assertEqual([m['spread_factor'] for _, _, m in rows[1:]], [.70, .55])
        for _, _, m in rows[1:]:
            np.testing.assert_array_equal(m['exposure'], self.raw+15)

    def test_opt_in_gpu_fallback(self):
        with patch.object(temporal, 'runner', side_effect=[RuntimeError(), (None, ['CPU'])]), \
                patch.object(consensus, 'branches', return_value=(self.path, self.path)), \
                patch.object(consensus, 'supplement', return_value=self.rows) as extra, \
                patch.object(shutter, 'select', return_value=self.rows):
            rows, hardware = shutter.predict(self.raw, 'm', motion_consensus=True)
            self.assertEqual(hardware, ['CPU'])
            extra.assert_called_once_with(self.raw, self.path, self.rows)
            self.assertEqual(rows, self.rows)
