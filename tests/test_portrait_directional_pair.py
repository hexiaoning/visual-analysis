import unittest
from unittest.mock import Mock, patch

import numpy as np

import portrait_directional_pair as pair
import portrait_shutter_path as shutter


class DirectionalPairs(unittest.TestCase):
    def setUp(self):
        self.raw = np.full((512, 512, 3), 105, np.uint8)
        self.rows = [(2, self.raw, {})]

    def test_constant_motion_absent(self):
        model = Mock(side_effect=lambda x: np.stack([x]*4))
        infer = Mock()
        self.assertIs(pair.revise(self.raw, self.rows, model, infer), self.rows)
        self.assertEqual(model.call_count, 8)
        infer.assert_not_called()

    def test_other_modes_untouched(self):
        for rows in ([], self.rows*2, [(80, self.raw, {})]):
            self.assertIs(pair.revise(self.raw, rows, None, None), rows)
            result, devices = pair.expand(self.raw, rows, None, None, 'CPU')
            self.assertIs(result, rows)
            self.assertEqual(devices, 'CPU')

    def test_invalid_predictions(self):
        for output in (np.zeros((4, 16, 16)), np.full((4, 192, 192), np.nan)):
            with self.assertRaises(ValueError):
                pair.hypotheses(self.raw, lambda x: output)

    def test_whole_exposure_reflection(self):
        p = np.arange(4, dtype='f')[:, None, None]*.015
        model = Mock()
        model.side_effect = [lambda x: x+p, lambda x: x+p[::-1]]*4
        axes = pair.hypotheses(self.raw, lambda x: model()(x))
        for angle, residual, score, energy in axes:
            self.assertGreater(score, .99)
            self.assertGreater(energy, 0)
            np.testing.assert_allclose(residual[:, 96, 96], p[:, 0, 0]*255, atol=.0001)

    def test_gate_both_directions_and_both_photos(self):
        infer = Mock(return_value=self.raw)
        record = dict(mean=.94, min=.82, correlation=.9, noise=.3, pre_detail=1.)
        inside = {170: record, 173: record}
        outside = {170: record, 173: dict(record, min=.4)}
        with patch.object(pair, 'hypotheses', return_value=[]), \
                patch.object(pair, '_bracket', return_value=([self.raw]*2, {})), \
                patch.object(pair.shared, 'register', return_value=self.raw), \
                patch.object(pair, '_warp', return_value=(self.raw, self.raw+8)), \
                patch.object(pair.detail, 'different', side_effect=[True, False, True, True, True, True]), \
                patch.object(pair.anchor, 'measurements', side_effect=[outside, inside]):
            accepted = pair.revise(self.raw, self.rows, None, infer)
        infer.assert_called_once()
        self.assertEqual([i for i, _, _ in accepted], [170, 173])
        for i, photo, m in accepted:
            self.assertEqual(m['texture_level'], .75)
            np.testing.assert_array_equal(photo, self.raw+6)
        self.assertEqual(len(self.rows), 1)

    def test_same_texture_has_no_new_geometry(self):
        fixed, moved = pair._warp(self.raw, self.raw, self.raw)
        np.testing.assert_array_equal(fixed, self.raw)
        np.testing.assert_array_equal(moved, self.raw)

    def test_cpu_fallback(self):
        with patch.object(pair.temporal, 'runner', side_effect=[RuntimeError('GPU'), (None, ['CPU'])]) as run, \
                patch.object(pair, 'revise', return_value=self.rows):
            result, devices = pair.expand(self.raw, self.rows, 'axes', 'face', 'source')
        self.assertIs(result, self.rows)
        self.assertEqual(devices, ['source', ['CPU']])
        self.assertEqual([call.args[1] for call in run.call_args_list], ['GPU', 'CPU'])

    def test_missing_detail_model(self):
        with self.assertRaises(ValueError):
            shutter.resolve(self.raw, None, direction_model='axis')
