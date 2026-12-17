import unittest
from unittest.mock import Mock, patch

import numpy as np

import portrait_local_shutter as local
import portrait_shutter_path as shutter


class LocalShutterTests(unittest.TestCase):
    def setUp(self):
        self.raw = np.full((512, 512, 3), 110, np.uint8)
        self.raw[::3] += 10
        self.rows = [(2, self.raw, dict(pre_detail=1., mean=.96))]
        self.valid = dict(mean=.97, min=.90, mid=.93, correlation=.92, noise=.4, pre_detail=1.2)

    def test_spatial_reversal(self):
        plane = np.tile(np.arange(512, dtype=np.float32), (512, 1))/512.
        infer = Mock(side_effect=[plane, plane[::-1, ::-1]])
        np.testing.assert_allclose(local.residual(self.raw, infer), plane*255.)
        self.assertEqual(infer.call_count, 2)

    def test_skip_static_sharp_and_textureless(self):
        for base, mean in [(4., .93), (2., .99)]:
            rows = [(2, self.raw, dict(mean=mean, pre_detail=base))]
            self.assertIs(local.expand(self.raw, rows, 'unused', [])[0], rows)
        self.assertFalse(local.needs_detail(np.zeros_like(self.raw), self.rows[0][2]))
        self.assertTrue(local.needs_detail(self.raw, self.rows[0][2]))

    def test_shape_and_finiteness(self):
        for bad in [np.zeros((32, 32)), np.full((512, 512), np.inf)]:
            with self.assertRaises(ValueError):
                local.propose(self.raw, self.raw, lambda x: bad)

    def test_other_modes_and_empty_results_skip_loading(self):
        for rows in ([], [(40, self.raw, {})], [(2, self.raw, {'projection': 'fine'})],
                     [(2, self.raw, {'detail_source': 'pcflow'})], [(170, self.raw, {})]):
            result, hw = local.expand(self.raw, rows, 'missing', 'original')
            self.assertIs(result, rows)
            self.assertEqual(hw, 'original')

    def test_contrast_noise_and_support(self):
        self.assertTrue(local.accepted(self.valid, 1.))
        for k, value in [('pre_detail', .8), ('pre_detail', 1.6), ('noise', .8), ('mid', .77),
                         ('mean', .94), ('min', .79), ('correlation', .89)]:
            self.assertFalse(local.accepted(dict(self.valid, **{k: value}), 1.))

    def test_both_duplicate_directions_and_preserve_other_row(self):
        rows = [*self.rows, (60, self.raw+5, {})]
        with patch.object(local, 'propose', return_value=self.raw+8), \
                patch.object(local.anchor, 'measurements', return_value={2: self.valid}), \
                patch.object(local.detail, 'different', side_effect=[True, False, True, True]):
            self.assertIs(local.revise(self.raw, rows, None), rows)
            out = local.revise(self.raw, rows, None)
        self.assertIs(out[0][2]['local_guide'], self.raw)
        self.assertEqual(out[0][2]['condition'], 'local-shutter')
        self.assertIs(out[1], rows[1])
        self.assertNotIn('condition', rows[0][2])

    def test_runtime_fallback_and_wrong_model(self):
        with patch('portrait_exposure_states.runner', side_effect=[RuntimeError('gpu'),
                   (lambda x: x[None]*0., ['CPU'])]):
            result, hw = local.expand(self.raw, self.rows, 'model', ['GPU'])
        self.assertIs(result, self.rows)
        self.assertEqual(hw, [['GPU'], ['CPU']])
        with patch('portrait_exposure_states.runner', return_value=(lambda x: x, ['CPU'])):
            with self.assertRaises(ValueError):
                local.expand(self.raw, self.rows, 'model', [], cpu=True)

    def test_disabled_by_default(self):
        with patch.object(shutter, 'predict', return_value=(self.rows, 'device')), \
                patch.object(local, 'expand', return_value=(self.rows, [])) as run:
            shutter.resolve(self.raw, 'unused')
            run.assert_not_called()
            shutter.resolve(self.raw, 'unused', local_model='new', cpu=True)
            run.assert_called_once_with(self.raw, self.rows, 'new', 'device', cpu=True)
