import unittest
from unittest.mock import patch

import numpy as np

import portrait_tone_hypotheses as tone


class ToneHypothesesTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(682)
        cls.pic = rng.integers(0, 256, (512, 512, 3), dtype=np.uint8)
        cls.weights = tone.octave.fit([cls.pic[..., 0].copy()])
        cls.raw = rng.integers(0, 256, (32, 32, 3), dtype=np.uint8)
        cls.profiles, cls.threshold = tone.calibrate([cls.raw, cls.raw//2, cls.raw//3])

    def test_neutral_is_the_original_area_camera(self):
        for n in (32, 64):
            raw = self.pic[:n, :n].copy()
            c = tone.Response(raw)
            np.testing.assert_array_equal(c.forward(self.pic), c.grid.forward(self.pic))
            np.testing.assert_array_equal(c.preview(self.pic), self.pic)
            np.testing.assert_array_equal(c.invert(raw), raw)

    def test_every_code_has_a_preimage_even_with_flat_profiles(self):
        for n in (32, 64):
            raw = np.arange(n*n*3).reshape(n, n, 3).astype(np.uint8)
            target = np.broadcast_to([0., 96., 255.], (99, 3))
            c = tone.Response(raw, target)
            low, high = c.bounds(raw)
            self.assertTrue(np.all(low <= high))
            y = c.project(raw, self.pic)
            m = 512//n
            sums = y.astype(int).reshape(n, m, n, m, 3).sum((1, 3))
            # Count exact cut crossings without invoking the forward implementation.
            for j in range(3):
                codes = (sums[..., j, None] >= c.cuts[j]).sum(axis=-1)
                np.testing.assert_array_equal(codes, raw[..., j])

    def test_fit_and_prediction_do_not_mutate_observation(self):
        raw = self.raw.copy()
        with patch.object(tone, 'different', return_value=False):
            rows, score, reason = tone.predict(raw, self.weights, self.profiles, 0.,
                                              lambda x: x, None)
        self.assertIsNone(reason)
        self.assertEqual(len(rows), 1)
        self.assertEqual(score, tone.deviation(raw, self.profiles))
        self.assertFalse(rows[0].adjusted)
        np.testing.assert_array_equal(rows[0].response.forward(rows[0].face), self.raw)
        np.testing.assert_array_equal(raw, self.raw)

    def test_pair_needs_bidirectional_distinction_and_stable_opening(self):
        face = tone.Candidate(self.pic, tone.Response(self.raw), 0., False)
        with patch.object(tone, 'different', side_effect=[True, False]):
            self.assertIsNone(tone.distinction(face, face, None))
        with patch.object(tone, 'different', return_value=True), \
                patch.object(tone.opening, 'measure', return_value=None):
            self.assertIsNone(tone.distinction(face, face, None))
        with patch.object(tone, 'distinction', return_value='eyes'):
            rows, _, reason = tone.predict(self.raw, self.weights, self.profiles,
                                           1000., lambda x: x, None)
            self.assertEqual(reason, 'eyes')
            self.assertEqual([v.adjusted for v in rows], [False, True])

    def test_adjustment_needs_low_contrast_or_deep_shadow(self):
        # Bright but flat, strongly shaded, and normal wide-range controls.
        for code, state in ((185, True), (8, True)):
            raw = np.full_like(self.raw, code)
            self.assertEqual(tone.prefer_adjustment(raw, self.profiles, 1.), state)
        self.assertFalse(tone.prefer_adjustment(self.raw, self.profiles, 0.))

    def test_bad_profile_and_bad_input(self):
        with self.assertRaises(ValueError):
            tone.calibrate([self.raw]*2)
        with self.assertRaises(ValueError):
            tone.Response(self.raw, self.profiles[0, ::-1])
        with self.assertRaises(ValueError):
            tone.Response(self.raw.astype(float))
        with self.assertRaises(ValueError):
            tone.deviation(self.raw, np.full((4, 99, 3), np.nan))
        with self.assertRaises(ValueError):
            tone.Response(self.raw).forward(self.raw)
        with self.assertRaises(ValueError):
            tone.propose(self.raw, self.weights, None, lambda x: None)
