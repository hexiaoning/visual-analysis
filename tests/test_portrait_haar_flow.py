import unittest
from unittest.mock import patch

import cv2
import numpy as np

import portrait_haar_flow as flow
from portrait_preimage import BlockMeanCamera


def upsample(image, level):
    return np.tile(image.repeat(2, 2).repeat(2, 3), (1, 4, 1, 1))


def zero(features, state):
    return np.zeros_like(state)


class HaarTests(unittest.TestCase):
    def test_three_details_conserve_luma_before_clipping(self):
        raw = np.full((32, 32, 3), 100., np.float32)
        guide, contrast = flow._condition(raw)
        self.assertEqual(guide.shape, (10, 32, 32))
        state = np.ones((3, 32, 32), np.float32)
        restored = flow._synthesize(raw, contrast, state)
        self.assertGreater(restored.std(), 0.)
        reduced = cv2.resize(restored, (32, 32), interpolation=cv2.INTER_AREA)
        np.testing.assert_allclose(reduced, raw, atol=.0001)

    def test_fixed_seed_signed_draws_and_clipping(self):
        raw = np.full((32, 32, 3), 118, np.uint8)
        raw[0] = (0, 255, 32)
        original = raw.copy()
        p = flow.sample(raw, zero, upsample, 42)
        q = flow.sample(raw, zero, upsample, 42, sign=-1)
        np.testing.assert_array_equal(flow.sample(raw, zero, upsample, 42), p)
        self.assertFalse(np.array_equal(p, q))
        np.testing.assert_array_equal(raw, original)
        for pic in (p, q):
            np.testing.assert_array_equal(BlockMeanCamera(16).forward(pic), raw)

    def test_each_finished_candidate_replays(self):
        x = np.full((64, 64, 3), 106, np.uint8)
        x[19:30] = (0, 245, 255)
        rows = flow.predict(x, zero, upsample, lambda image: image)
        self.assertEqual([j for j, _, _ in rows], [0])
        np.testing.assert_array_equal(BlockMeanCamera(8).forward(rows[0][1]), x)

    def test_compare_both_ways_and_check_all_previous(self):
        a, b, c = [np.full((512, 512, 3), 10*k, np.uint8) for k in range(3)]
        with patch.object(flow, 'different', side_effect=lambda x, y: x is a or y is a):
            self.assertEqual(flow._accept([a, b, c], [1., 1.2, 1.]), [0, 2])
        with patch.object(flow, 'different', return_value=True):
            self.assertEqual(flow._accept([a, b, c], [1., 1.45, 1.3]), [0, 2])
        with patch.object(flow, 'different', side_effect=lambda x, y: x is a):
            self.assertEqual(flow._accept([a, b, c], [1., 1., 1.]), [0])

    def test_reject_malformed_prediction(self):
        x = np.zeros((32, 32, 3), np.uint8)
        for velocity in [lambda f, s: s*float('nan'), lambda f, s: f]:
            with self.assertRaises(ValueError):
                flow.sample(x, velocity, upsample, 1)
        for options in (dict(steps=1), dict(until=512), dict(temperature=np.nan), dict(sign=0)):
            with self.assertRaises(ValueError):
                flow.sample(x, zero, upsample, 0, **options)
        with self.assertRaises(ValueError):
            flow.predict(x, zero, upsample, lambda pic: pic[:42])
        with self.assertRaises(ValueError):
            flow.predict(x[:18], zero, upsample, lambda pic: pic)
        with self.assertRaises(FileNotFoundError):
            flow.local_runner('not-present.onnx')
