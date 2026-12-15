import unittest
from unittest.mock import patch

import cv2
import numpy as np

import portrait_optical_detail as optical
import portrait_regional_light as light


class OpticalTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        y, x = np.indices((512, 512), dtype=np.float32)
        cls.flat = np.full((512, 512, 3), 137, np.uint8)
        rng = np.random.default_rng(7321)
        signal = 120.+60.*np.cos(x/14.)*np.sin(y/16.)
        grain = rng.normal(0, 1.3, signal.shape)
        cls.soft = cv2.cvtColor(np.uint8(signal+grain), cv2.COLOR_GRAY2BGR)
        cls.check = cv2.cvtColor(np.uint8(128.+42.*np.cos(x*.97+y*.53)), cv2.COLOR_GRAY2BGR)

    def test_no_prior_on_flat_or_periodic_grid(self):
        for sample in (self.flat, self.check):
            result = optical.propose(sample, lambda _: self.fail('unexpected inference'))
            self.assertIsNone(result)

    def test_generated_detail_is_spatially_bounded(self):
        x = self.soft.copy()
        a = optical.compose(x, self.flat)
        b = optical.compose(x, self.check)
        outside = optical.shared._window() == 0
        np.testing.assert_array_equal(a[outside], b[outside])
        self.assertTrue(np.any(a[~outside] != b[~outside]))
        np.testing.assert_array_equal(x, self.soft)
        self.assertEqual(b.dtype, np.uint8)
        self.assertEqual(b.shape, x.shape)

    def test_condition_preserves_resolution_and_does_not_mutate(self):
        x = self.soft.copy()
        self.assertTrue(optical.diffuse(x))
        z = optical.condition(x)
        self.assertEqual(x.shape, z.shape)
        self.assertEqual(z.dtype, np.uint8)
        np.testing.assert_array_equal(x, self.soft)
        with self.assertRaises(ValueError):
            optical.condition(x[:500])

    def test_rejected_extra_uses_previous_source_even_when_counted(self):
        stats = light.m.measure(self.soft, self.soft)
        views = [self.flat]*3
        with patch.object(light, 'select_source', return_value=(self.soft, stats)), \
             patch.object(light.m, 'supported', return_value=False):
            previous = light.compose(self.soft, views)
            result = light.compose(self.soft, views, predict=lambda _: self.flat)
        self.assertEqual(result['rows'], previous['rows'])
        self.assertEqual(result['tested'], 4)
        self.assertFalse(result['rows'][0]['optical'])

    def test_verified_primary_does_not_create_a_duplicate(self):
        with patch.object(light.m, 'supported', return_value=True), \
             patch.object(light.m, 'separated', return_value=False), \
             patch.object(light, 'select_source', side_effect=AssertionError):
            result = light.compose(self.soft, [self.flat]*3, predict=lambda _: self.check)
        self.assertEqual(len(result['rows']), 1)
        self.assertTrue(result['rows'][0]['hybrid'])
        self.assertTrue(result['rows'][0]['optical'])
        self.assertEqual(result['rows'][0]['route'], [-1])
