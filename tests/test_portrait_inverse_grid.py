import unittest
from unittest.mock import patch

import cv2
import numpy as np

import portrait_inverse_grid as grid
import portrait_regional_light as light


class InverseGridTests(unittest.TestCase):
    @staticmethod
    def crop(width=73, height=73):
        rng = np.random.default_rng(1401)
        low = rng.normal(127., 28., (height, width)).astype('f')
        large = cv2.resize(low, (512, 512), interpolation=cv2.INTER_LINEAR)
        noisy = large+rng.normal(0., 2., large.shape)
        return cv2.cvtColor(grid._bytes(noisy), cv2.COLOR_GRAY2BGR)

    def test_recovers_clean_samples_without_quantization(self):
        low = np.random.default_rng(3).uniform(15., 240., (77, 77)).astype('f')
        large = cv2.resize(low, (512, 512), interpolation=cv2.INTER_LINEAR)
        np.testing.assert_allclose(grid.samples(large, 77), low, atol=.001)

    def test_detects_uneven_intervals(self):
        for side in (39, 69, 100, 132):
            with self.subTest(side=side):
                self.assertEqual(grid.estimate(self.crop(side, side)), side)

    def test_abstains_before_prediction(self):
        flat = np.full((512, 512, 3), 120, np.uint8)
        noise = np.random.default_rng(14).integers(0, 256, flat.shape, dtype=np.uint8)
        for raw in (flat, noise, self.crop(67, 90), self.crop(28, 28)):
            self.assertIsNone(grid.propose(raw, lambda _: self.fail('unexpected prediction')))

    def test_replay_filter_and_input_preservation(self):
        raw = self.crop()
        saved = raw.copy()
        calls = []

        def predict(x):
            calls.append(x.shape)
            return x

        with patch.object(grid.shared, 'supported', return_value=False):
            self.assertIsNone(grid.propose(raw, predict))
        with patch.object(grid.shared, 'supported', return_value=True):
            pic, stats = grid.propose(raw, predict)
        self.assertEqual(calls, [raw.shape, raw.shape])
        self.assertEqual(stats['grid_size'], 73)
        self.assertIn('correlation', stats)
        self.assertEqual(pic.dtype, np.uint8)
        self.assertEqual(pic.shape, saved.shape)
        np.testing.assert_array_equal(raw, saved)

    def test_rejects_wrong_shapes_and_dtypes(self):
        for bad in (self.crop()[:, :, 0], self.crop().astype('f'), self.crop()[1:]):
            with self.assertRaises(ValueError):
                grid.estimate(bad)

    def test_opt_in_reuses_prior_when_replay_fails(self):
        raw = self.crop()
        calls = []

        def predict(x):
            calls.append(x)
            return raw

        with patch.object(light.optical, 'diffuse', return_value=True), \
             patch.object(grid.shared, 'supported', side_effect=[False, True]):
            pic, stats = light._primary(raw, predict, True)
        self.assertEqual(len(calls), 1)
        self.assertNotIn('grid_size', stats)
        np.testing.assert_array_equal(pic, light.optical.compose(raw, raw))

    def test_opt_in_preserves_deduplication_and_default(self):
        raw = self.crop()
        with patch.object(grid, 'estimate', side_effect=AssertionError), \
             patch.object(light.optical, 'diffuse', return_value=False):
            self.assertIsNone(light._primary(raw, lambda _: raw, False))
        with patch.object(grid.shared, 'supported', return_value=True), \
             patch.object(grid.shared, 'separated', return_value=False):
            result = light.compose(raw, [raw], predict=lambda _: raw, inverse_grid=True)
        self.assertEqual(result['tested'], 2)
        self.assertEqual(len(result['rows']), 1)
        self.assertEqual(result['rows'][0]['grid_size'], 73)
