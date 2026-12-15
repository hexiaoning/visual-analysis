import unittest
from unittest.mock import patch

import numpy as np

import portrait_opening as opening


class OpeningTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.crop = np.full((512, 512, 3), 127, np.uint8)
        cls.fine = dict(left=.24, right=.23, mouth=.21)
        cls.closed = np.array([[5., 7., 2.], [6., 6., 1.]])

    def test_opening_is_area_per_corner_distance_at_both_scales(self):
        calls = []

        def infer(blob):
            self.assertEqual(blob.shape, (1, 3, 256, 256))
            scale = [.80, .74][len(calls)]
            calls.append(scale)
            points = np.zeros((1, 98, 2), np.float32)
            loop = np.float32([[-24, 0], [-12, -4], [0, -4], [12, -4],
                               [24, 0], [12, 4], [0, 4], [-12, 4]])
            for start, x, y in [(60, 193, 240), (68, 319, 240), (88, 256, 373)]:
                points[0, start:start+8] = (loop+[x-256, y-306])*scale/127.5
            return points

        data = opening.measure(self.crop, infer)
        np.testing.assert_allclose(data, np.full((2, 3), 6.), atol=1.e-4)

    def test_rejects_invalid_or_degenerate_geometry(self):
        for value in [np.zeros((1, 68, 2)), np.full((1, 98, 2), np.nan)]:
            with self.assertRaises(ValueError):
                opening.measure(self.crop, lambda _: value)
        self.assertIsNone(opening.measure(self.crop, lambda _: np.zeros((1, 98, 2))))
        self.assertIsNone(opening.change(None, self.closed, self.fine))

    def test_both_eyes_and_both_scales_must_agree(self):
        a = self.closed
        b = a+[5., 4., 1.]
        self.assertEqual(opening.change(a, b, self.fine), 'eyes')
        self.assertEqual(opening.change(b, a, self.fine), 'eyes')
        self.assertIsNone(opening.change(a, b, dict(self.fine, right=.01)))
        self.assertIsNone(opening.change(a, a+[5., -5., 1.], self.fine))
        b[1] = a[1]
        self.assertIsNone(opening.change(a, b, self.fine))

    def test_mouth_change_needs_local_evidence(self):
        a = self.closed
        b = a+[0., 0., 7.]
        self.assertEqual(opening.change(a, b, self.fine), 'mouth')
        self.assertIsNone(opening.change(a, b, dict(self.fine, mouth=.12)))

    def test_retain_first_choice_and_require_pairwise_differences(self):
        pictures = {k: k for k in range(3)}
        records = {k: dict(correlation=.95-.05*k, min=.8) for k in pictures}
        distinct = {(0, 1): False, (0, 2): False, (1, 2): False}
        sig = {k: (k, k) for k in pictures}
        with patch.object(opening, 'distance', return_value=self.fine), \
             patch.object(opening, 'measure', side_effect=lambda k, _: self.closed+([4., 5., 0.] if k else 0)) as m:
            keep = opening.extend(pictures, sig, records, distinct, (0,), None)
        self.assertEqual(keep, (0, 1))
        self.assertEqual(m.call_count, 3)
        self.assertEqual(records[1]['opening'], [{'other': 0, 'region': 'eyes'}])

    def test_tone_only_and_small_shifts_do_not_need_landmarks(self):
        raw = np.random.default_rng(741).normal(100, 16, (512, 512)).astype('f')
        shifted = np.roll(raw, 2, axis=1)*.6+22
        sig = {0: (raw,), 1: (shifted,)}
        records = {k: dict(correlation=.9, min=.86) for k in sig}
        with patch.object(opening, 'measure', side_effect=AssertionError):
            result = opening.extend({}, sig, records, {(0, 1): False}, (0,), None)
        self.assertEqual(result, (0,))
