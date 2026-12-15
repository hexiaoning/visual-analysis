import unittest
from unittest.mock import patch

import cv2
import numpy as np

import portrait_exposure_prior as exposure
import portrait_regional_light as light


class ExposurePriorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        y, x = np.indices((512, 512), dtype=np.float32)
        cls.stripes = 15.*np.cos(2.*np.pi*(x*33+y*23)/512.)
        cls.light = 76.+35.*np.sin(x/17.)*np.cos(y/15.)
        cls.flat = np.full((512, 512, 3), 127, np.uint8)
        low = cv2.resize(cls.light, (72, 72), interpolation=cv2.INTER_AREA)
        gray = np.uint8(np.rint(cv2.resize(low, (512, 512))+cls.stripes))
        cls.source = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)

    def test_low_frequency_beat_reduced_without_losing_shading(self):
        fixed = exposure._reject_stripes(self.light+self.stripes)
        roi = np.s_[80:432, 80:432]
        self.assertLess(float(np.std((fixed-self.light)[roi])), 2.)
        self.assertLess(abs(float(fixed.mean()-self.light.mean())), .1)

    def test_abstain_without_structure_or_sampling_evidence(self):
        with self.assertRaises(ValueError):
            exposure.propose(self.flat[:123], None)
        for z in (self.flat, np.repeat(np.uint8(self.light)[..., None], 3, 2)):
            with patch.object(exposure, 'estimate', return_value=None):
                self.assertIsNone(exposure.propose(z, lambda _: self.fail('inference')))

    def test_texture_and_stripes_alone_do_not_activate(self):
        rng = np.random.default_rng(42)
        y = rng.normal(125., 75., (512, 512)).astype('f')
        self.assertFalse(exposure._weak(y, y, 125))
        self.assertFalse(exposure._weak(y, np.full_like(y, 110.), 98))

    def test_compensation_does_not_mutate_input_and_checks_prediction(self):
        saved = self.source.copy()
        seen = []

        def predict(frame):
            seen.append(frame)
            return frame

        with patch.object(exposure, '_weak', return_value=True), \
             patch.object(exposure.shared, 'supported', return_value=True):
            result, stats = exposure.propose(self.source, predict)
            with self.assertRaises(ValueError):
                exposure.propose(self.source, lambda frame: frame[:100])
        self.assertEqual(len(seen), 1)
        self.assertGreater(float(seen[0].mean()), float(saved.mean()))
        self.assertEqual(result.shape, self.source.shape)
        self.assertEqual(result.dtype, np.uint8)
        self.assertTrue(stats['exposure'])
        self.assertIn('correlation', stats)
        np.testing.assert_array_equal(self.source, saved)

    def test_rejected_prediction_is_never_shown(self):
        with patch.object(exposure, '_weak', return_value=True), \
             patch.object(exposure.shared, 'supported', return_value=False):
            self.assertIsNone(exposure.propose(self.source, lambda pic: pic))

    def test_opt_in_and_primary_fallback(self):
        stats = light.m.measure(self.source, self.source)
        with patch.object(exposure, 'propose', return_value=None) as propose, \
             patch.object(light, '_primary', return_value=(self.source, stats)) as primary, \
             patch.object(light.m, 'supported', return_value=False):
            before = light.compose(self.source, [self.flat], predict=lambda x: x)
            propose.assert_not_called()
            after = light.compose(self.source, [self.flat], predict=lambda x: x, exposure=True)
            self.assertEqual(before, after)
            self.assertEqual(primary.call_count, 2)
            propose.assert_not_called()

    def test_rejected_primary_can_try_compensation(self):
        with patch.object(exposure, 'propose', return_value=None) as propose, \
             patch.object(light, '_primary', return_value=None), \
             patch.object(light, 'select_source', return_value=None), \
             patch.object(light.m, 'supported', return_value=False):
            light.choose(self.source, [self.flat], predict=lambda x: x, exposure=True)
            self.assertEqual(propose.call_count, 1)

    def test_only_one_source_estimate_after_selection(self):
        stats = dict(light.m.measure(self.source, self.source), hybrid=True, exposure=True)
        with patch.object(exposure, 'propose', return_value=(self.source, stats)), \
             patch.object(light, '_primary', return_value=None), \
             patch.object(light.m, 'separated', return_value=False):
            result = light.compose(self.source, [self.source], predict=lambda x: x, exposure=True)
        self.assertEqual(len(result['rows']), 1)
        self.assertTrue(result['rows'][0]['exposure'])
        self.assertEqual(result['rows'][0]['route'], [-1])
