import unittest
from unittest.mock import patch

import numpy as np

import portrait_equal_exposure as camera


class EqualExposureTest(unittest.TestCase):
    def setUp(self):
        self.raw = np.random.default_rng(79).integers(0, 256, (512, 512, 3), dtype=np.uint8)

    def test_rounding_and_no_wrap(self):
        a = np.full_like(self.raw, [0, 255, 254])
        b = np.full_like(self.raw, [1, 255, 255])
        np.testing.assert_array_equal(camera.expose(a, b), np.full_like(a, [1, 255, 255]))
        np.testing.assert_array_equal(camera.expose(b, a), camera.expose(a, b))

    def test_exact_even_at_saturation_and_reversal(self):
        raw = self.raw
        raw[:80] = [0, 1, 255]
        a, b = camera._split(raw, 35, -9)
        c, d = camera._split(raw, -35, 9)
        self.assertGreater(np.count_nonzero(a != b), 10000)
        np.testing.assert_array_equal(a, d)
        np.testing.assert_array_equal(b, c)
        np.testing.assert_array_equal(a.astype(int) + b, 2 * raw.astype(int))
        np.testing.assert_array_equal(camera.expose(a, b), raw)

    def test_recovers_repeated_offset(self):
        raw = camera.expose(self.raw, np.roll(self.raw, (9, 31), axis=(0, 1)))
        x, y, score = camera._offset(raw)
        self.assertIn((x, y), [(31, 9), (-31, -9)])
        self.assertGreater(score, .10)

    def test_needs_both_directions_and_strong_peak(self):
        self.assertEqual(camera.propose(np.zeros_like(self.raw)), ())
        with patch.object(camera, '_offset', return_value=(12, 6, .20)):
            with patch.object(camera, 'different', side_effect=[True, False]):
                self.assertEqual(camera.propose(self.raw), ())
            with patch.object(camera, 'different', return_value=True):
                pair = camera.propose(self.raw)
                np.testing.assert_array_equal(camera.expose(*pair), self.raw)

    def test_rejects_unsupported_camera_inputs(self):
        for a in (self.raw.astype(float), self.raw[:, :, 0], self.raw[:256]):
            with self.assertRaises(ValueError):
                camera.propose(a)
            with self.assertRaises(ValueError):
                camera.expose(self.raw, a)
