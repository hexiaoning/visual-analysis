import unittest
from unittest.mock import patch

import numpy as np

import portrait_layer_colour as colour
import portrait_layer_shading as shading
import portrait_sampling_layers as layers


class LayerColourTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        y, x = np.indices((512, 512))
        a = np.rint(25*np.sin(x*.35)).astype(np.int16)
        b = np.rint(25*np.sin(y*.42)).astype(np.int16)
        tint = np.rint(.4*a).astype(np.int16)[..., None]*np.array([-1, 0, 1])
        cls.raw = np.uint8(128+(a+b)[..., None]+tint)
        cls.pair = layers._pair(cls.raw, (a-b).astype('f'))
        cls.target = np.uint8(128+2*a[..., None]+2*tint)

    def test_colour_tracks_the_layer_with_the_matching_edges(self):
        first, second = colour.distribute(self.raw, self.pair)
        old = np.mean(np.abs(self.pair[0].astype(float)-self.target))
        new = np.mean(np.abs(first.astype(float)-self.target))
        self.assertLess(new, old*.5)
        np.testing.assert_array_equal(first.astype(int)+second, self.raw.astype(int)*2)
        for src, result in zip(self.pair, (first, second)):
            np.testing.assert_array_equal(src.sum(2), result.sum(2))

    def test_swapping_layers_swaps_results(self):
        ab = colour.distribute(self.raw, self.pair)
        ba = colour.distribute(self.raw, self.pair[::-1])
        np.testing.assert_array_equal(ab, ba[::-1])

    def test_gamut_limits_and_rounding(self):
        rng = np.random.default_rng(87)
        field = rng.uniform(-150., 150., self.raw.shape).astype(np.float32)
        bound = rng.integers(0, 128, self.raw.shape).astype(np.float32)
        field[0, 0] = (70.5, -40., -30.5)
        change = colour._balanced(field, bound)
        self.assertTrue((np.abs(change) <= bound).all())
        np.testing.assert_array_equal(change, np.rint(change))
        np.testing.assert_array_equal(change.sum(2), 0.)

    def test_achromatic_input_keeps_intensity_pair(self):
        raw = np.uint8(self.raw.mean(2, keepdims=True).repeat(3, axis=2))
        pair = layers._pair(raw, self.pair[0].astype('f').mean(2)-raw.mean(2))
        np.testing.assert_array_equal(colour.distribute(raw, pair), pair)

    def test_invalid_pair(self):
        with self.assertRaises(ValueError):
            colour.distribute(self.raw, (self.raw, self.pair[1]))

    def test_colour_only_after_distinctness_check(self):
        with patch.object(layers, 'separate', return_value=(self.pair, {'grids': []})), \
             patch('portrait_layer_appearance.representatives', return_value=((1,), {})), \
             patch.object(colour, 'distribute', side_effect=AssertionError):
            items, info = layers.hypotheses(self.raw, local_colour=True)
        self.assertNotIn('local_colour', info)
        self.assertEqual(len(items), 1)
        np.testing.assert_array_equal(items[0], self.pair[1])

    def test_default_and_opt_in(self):
        with patch.object(layers, 'separate', return_value=(self.pair, {'grids': []})), \
             patch('portrait_layer_appearance.representatives', return_value=((0, 1), {})):
            old, _ = layers.hypotheses(self.raw)
            new, info = layers.hypotheses(self.raw, local_colour=True)
        np.testing.assert_array_equal(old, self.pair)
        self.assertTrue(info['local_colour'])
        self.assertFalse(np.array_equal(new, old))

    def test_gradient_projection_retains_spatial_variation(self):
        field = np.random.default_rng(17).normal(size=(64, 64)).astype('f')
        restored = shading._integrate(*shading._gradient(field))
        np.testing.assert_allclose(restored, field-field.mean(), atol=2.e-5)

    def test_combined_path_preserves_average_and_layer_count(self):
        with patch.object(layers, 'separate', return_value=(self.pair, {'grids': []})), \
             patch('portrait_layer_appearance.representatives', return_value=((0, 1), {})):
            (a, b), info = layers.hypotheses(self.raw, balance_shading=True)
        self.assertTrue(info['local_colour'])
        self.assertTrue(info['balanced_shading'])
        np.testing.assert_array_equal(a.astype(int)+b, self.raw.astype(int)*2)

    def test_recheck_needs_two_independent_harmonics_and_lower_error(self):
        grids = [[97., 0., 0., 0.], [120., 2., 0., 0.]]
        with patch.object(layers, '_fundamental', return_value=grids), \
             patch.object(layers, '_harmonics', return_value=(None, None)), \
             patch.object(layers, '_refine', return_value=grids), \
             patch.object(layers, '_solve', side_effect=[
                 (None, .32), (None, .27), (None, .295), (None, .25), (1, .23)]):
            self.assertIsNone(layers._retry(self.raw, grids, .34))
            self.assertIsNone(layers._retry(self.raw, grids, .34))
            self.assertEqual(layers._retry(self.raw, grids, .34), (grids, 1, .23))

    def test_large_mismatch_never_tries_another_grid(self):
        with patch.object(layers, '_peaks', return_value=([1, 2], False)), \
             patch.object(layers, '_solve', return_value=(None, .67)), \
             patch.object(layers, '_retry', side_effect=AssertionError):
            pair, info = layers.separate(self.raw)
        self.assertFalse(pair)
        self.assertEqual(info['reason'], 'poor-fit')

    def test_featureless_crop_has_no_primary_peaks(self):
        grids = [[97., 0., 0., 0.], [120., 2., 0., 0.]]
        self.assertFalse(layers._fundamental(np.zeros_like(self.raw), grids))
