import unittest

import cv2
import numpy as np

from portrait_shutter_consensus import face_preview, solve, select


class ShutterConsensusTest(unittest.TestCase):
    def setUp(self):
        x = np.full((512, 512, 3), 32, np.uint8)
        x[:, 110:400:14] = 220
        self.x = cv2.GaussianBlur(x, (7, 7), .9)
        self.v = np.zeros((8, 8, 2), 'f')
        self.v[..., 0] = 4.

    def test_motion_choice_and_reversal(self):
        zero = self.v * 0
        _, _, _, parts = solve(self.x, self.x, self.v, steps=0)
        blurred = np.rint(np.mean(parts, 0)).astype(np.uint8)
        cost, err, center, samples = solve(blurred, self.x, self.v)
        self.assertLess(cost, solve(blurred, self.x, zero)[0])
        self.assertLess(err, 1.)
        reverse = solve(blurred, self.x, -self.v)
        np.testing.assert_array_equal(center, reverse[2])
        np.testing.assert_array_equal(samples, reverse[3][::-1])

    def test_refinement(self):
        observed = cv2.GaussianBlur(self.x, (5, 5), 1.1)
        cost, err, center, _ = solve(observed, self.x, self.v*0)
        self.assertLess(err, cost)
        self.assertLessEqual(np.max(abs(self.x.astype(int)-center)), 24)
        with self.assertRaises(ValueError):
            solve(observed, self.x, self.v*5)

    def test_one_complete_pair_or_anchor(self):
        scores = [1., .25, .5]
        fit = [1., 1., .64, .92, .88, .95, .9]
        self.assertEqual(select(scores, fit, lambda i, j: True), [4, 5])
        self.assertEqual(select(scores, fit, lambda i, j: i == 0), [0, 1])
        self.assertEqual(select(scores, fit, lambda i, j: False), [6])
        self.assertEqual(select(scores, [0.]*7, lambda i, j: True), [])
        with self.assertRaises(ValueError):
            select(scores, fit[:-1], None)

    def test_preview_retains_background(self):
        guide = np.flip(self.x, axis=1).copy()
        out = face_preview(self.x, guide)
        self.assertEqual(out.dtype, np.uint8)
        np.testing.assert_array_equal(out[:, :30], self.x[:, :30])
        self.assertFalse(np.array_equal(out, self.x))
        np.testing.assert_array_equal(face_preview(guide, guide), guide)
        with self.assertRaises(ValueError):
            face_preview(guide, self.x[:, :100])
