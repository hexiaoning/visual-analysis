import unittest
from unittest.mock import patch

import numpy as np

import portrait_local_detail as detail
import portrait_regional_light as light


class LocalDetailTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows, cls.cols = np.indices((512, 512), dtype=np.float32)
        cls.flat = np.full((512, 512, 3), 137, np.uint8)

    def test_constant_input_and_tiny_texture_do_not_trigger_colour_correction(self):
        for amplitude in (0., 2.):
            wave = amplitude*np.sin(self.cols*.25)
            raw = np.uint8(125.+wave[..., None]*np.float32([0., -.5, 1.]))
            with np.errstate(all="raise"):
                self.assertFalse(np.any(detail._support(self.rows*0.)))
                self.assertIs(detail.suppress_stripes(raw, raw), raw)

    def test_stripe_correction_is_directional_and_shape_safe(self):
        for slope in (-.18, 0., .18):
            wave = 28.*np.sin((self.cols+slope*self.rows)*2.*np.pi/20.)
            striped = np.uint8(128.+wave[..., None]*np.float32([0., -.5, 1.]))
            original = striped.copy()
            out = detail.suppress_stripes(striped, striped)
            self.assertEqual(out.shape, striped.shape)
            self.assertEqual(out.dtype, np.uint8)
            self.assertLess(out[80:-80, 80:-80, 2].std(), .4*striped[..., 2].std())
            self.assertLess(np.max(np.abs(out.astype(float)-original)), 27.)
            np.testing.assert_array_equal(striped, original)

    def test_extreme_view_cannot_overrule_a_pair(self):
        wave = np.uint8(132.+50.*np.sin(self.cols*.35))
        view = np.repeat(wave[..., None], 3, axis=2)
        with patch.object(detail, 'register', side_effect=lambda _, p: p):
            first = detail._consensus(self.flat, self.flat, [view, view, view])
            second = detail._consensus(self.flat, self.flat, [255-view, view, view])
        np.testing.assert_array_equal(first, second)
        np.testing.assert_array_equal(first[:140], self.flat[:140])
        # Both masks taper beyond the centres of the eyes and lips.
        eyes, _, mouth = detail._weights()
        outside = (eyes + mouth == 0)
        np.testing.assert_array_equal(first[outside], self.flat[outside])
        np.testing.assert_array_equal(first[302:315], self.flat[302:315])
        self.assertTrue(np.any(first[210:255] != self.flat[210:255]))

    def test_keep_measured_picture_when_consensus_lacks_support(self):
        base = self.flat.copy()
        prior = 255-base
        with patch.object(detail, '_propose', return_value=('weak', base)), \
             patch.object(detail, '_consensus', return_value=prior), \
             patch.object(detail.shared, 'measure', side_effect=lambda _, p: {'ok': p is base}), \
             patch.object(detail.shared, 'supported', side_effect=lambda stats: stats['ok']):
            picture, stats = detail.select_source(base, base, True, [prior]*3)
        self.assertIs(picture, base)
        self.assertFalse(stats['hybrid'])

    def test_incomplete_ensemble_skips_transfer(self):
        with patch.object(detail, '_propose', return_value=('faint', self.flat)), \
             patch.object(detail.shared, 'measure', return_value={}), \
             patch.object(detail.shared, 'supported', return_value=True), \
             patch.object(detail, '_consensus') as combine:
            _, stats = detail.select_source(self.flat, self.flat, True, [self.flat]*2)
        combine.assert_not_called()
        self.assertFalse(stats['hybrid'])

    def test_report_distinguishes_hybrid_from_measured_source(self):
        stats = {'local': {}, 'mean': 1., 'hybrid': True}
        with patch.object(light, 'choose', return_value=[(-1, self.flat, stats)]):
            row = light.compose(self.flat, [self.flat]*3)['rows'][0]
        self.assertTrue(row['hybrid'])
        self.assertEqual(row['route'], [-1])
