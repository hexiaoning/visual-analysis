from unittest import TestCase
from unittest.mock import Mock, patch

import numpy as np

import portrait_motion_layers as layers
import portrait_shutter_path as shutter


class LayerTest(TestCase):
    def setUp(self):
        self.src = np.full((512, 512, 3), 123, np.uint8)
        self.state = np.zeros((4, 192, 192), np.float32)
        self.record = dict(mean=.97, min=.9, correlation=.94, mid=.88, pre_detail=2., noise=.5)
        self.rows = [(2, self.src, self.record)]
        self.center = [self.src+1, self.src+2]
        self.ends = [[self.src-1], [self.src-2]]

    def test_state_time_flip(self):
        self.state[:, :, 100:] = np.arange(1, 5)[:, None, None]
        a = layers.refine(self.src, self.state, lambda z: z[1:])
        self.assertEqual(a.shape, (4, 384, 384))
        np.testing.assert_allclose(a[:, 7, -1], [1., 2., 3., 4.], atol=.001)

    def test_invalid_model(self):
        for prediction in (np.zeros((4, 192, 192)), np.full((4, 384, 384), np.nan)):
            with self.assertRaises(ValueError):
                layers.refine(self.src, self.state, lambda z: prediction)
        with self.assertRaises(ValueError):
            layers.refine(self.src, self.state[:3], None)

    def test_still_abstains(self):
        self.assertIs(self.rows, layers.revise(self.src, self.rows, self.state, None, None))
        self.assertFalse(layers.target([]))
        self.assertFalse(layers.target([(2, self.src, dict(projection={}))]))
        self.assertFalse(layers.target([(170, self.src, {})]))

    def test_skip_well_supported_or_textureless_input(self):
        with patch('portrait_projected_detail.texture_ratio', return_value=.3):
            self.assertTrue(layers.eligible(self.src, self.rows))
            for change in (dict(mean=.991), dict(pre_detail=5.)):
                self.assertFalse(layers.eligible(self.src, [(2, self.src, dict(self.record, **change))]))
        self.assertFalse(layers.eligible(self.src, self.rows))
        self.assertEqual(layers.expand(self.src, self.rows, None, None, None, []), (self.rows, []))

    def test_translation_alone_is_not_a_second_view(self):
        p = np.random.default_rng(3).integers(0, 255, self.src.shape, np.uint8)
        self.assertFalse(layers.distinct(np.roll(p, 3, axis=1), [(2, p, {})]))

    def test_choose_middle_by_support(self):
        with patch.object(layers.anchor, 'measurements', return_value={
                0: self.record, 1: dict(self.record, mid=.95)}), \
                patch.object(layers.detail, 'assess', return_value=None):
            out = layers.select(self.src, self.rows, self.center, self.ends)
        self.assertEqual([i for i, _, _ in out], [192])
        self.assertIs(out[0][2]['local_guide'], self.src)

    def test_keep_original_pair_on_collision(self):
        rows = self.rows + [(60, self.src-5, {})]
        with patch.object(layers.anchor, 'measurements', return_value={0: self.record}), \
                patch.object(layers.detail, 'assess', return_value=None), \
                patch.object(layers.detail, 'different', return_value=False):
            out = layers.select(self.src, rows, self.center, self.ends)
        self.assertEqual(out, rows)

    def test_joint_replay_uses_actual_endpoint(self):
        with patch.object(layers.anchor, 'measurements', return_value={0: dict(self.record, min=.1)}), \
                patch.object(layers.detail, 'assess', side_effect=[{}, None]), \
                patch.object(layers.detail, 'different', return_value=True):
            out = layers.select(self.src, self.rows, self.center, self.ends)
        self.assertEqual([x[0] for x in out], [2, 190])
        expected = np.average([self.ends[0][0], *self.center, self.ends[1][0]],
                              axis=0, weights=[1, 2, 2, 1])
        np.testing.assert_array_equal(out[1][2]['exposure'], layers._bytes(expected))

    def test_both_directions_required(self):
        with patch.object(layers.detail, 'different', side_effect=[True, False]):
            self.assertFalse(layers.distinct(self.center[0], self.rows))

    def test_gpu_fallback(self):
        with patch.object(layers, 'eligible', return_value=True), \
                patch('portrait_exposure_states.runner', side_effect=[RuntimeError(), (Mock(), ['CPU'])]), \
                patch('portrait_exposure_states.states', return_value=self.state):
            rows, devices = layers.expand(self.src, self.rows, None, None, None, [])
        self.assertIs(rows, self.rows)
        self.assertEqual(devices[-1], ['CPU'])

    def test_conflicting_options(self):
        with self.assertRaises(ValueError):
            shutter.resolve(self.src, None, layer_model='layer')
        with self.assertRaises(ValueError):
            shutter.resolve(self.src, None, layer_model='layer', optical_preview=True, detail_model='gf')
