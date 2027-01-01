import unittest

import cv2
import numpy as np

from portrait_phase_detail_992 import guide_prior, rebuild, transition


class TestPhaseDetail(unittest.TestCase):
    def setUp(self):
        self.a = np.full((512, 512, 3), 110, np.uint8)
        self.b = self.a.copy()
        self.b[:, 256:] = 210

    def test_no_flat_invention(self):
        np.testing.assert_array_equal(rebuild(self.a, self.b, 1.), self.a)

    def test_steeper_transition_with_bounded_changes(self):
        src = cv2.GaussianBlur(self.b, (0, 0), 4.)
        pic = rebuild(src, self.b, .5)
        self.assertGreater(int(pic[240, 257, 0])-int(pic[240, 254, 0]),
                           int(src[240, 257, 0])-int(src[240, 254, 0]))
        self.assertLessEqual(cv2.norm(src, pic, cv2.NORM_INF), 26.)
        self.assertLessEqual(cv2.norm(guide_prior(src, self.b), self.b, cv2.NORM_INF), 18.)

    def test_sign_and_weight(self):
        y = self.b[..., 0].astype('f')
        t = transition(y, y, 4., .8)
        np.testing.assert_allclose(t, -transition(-y, -y, 4., .8))
        np.testing.assert_array_equal(rebuild(self.b, self.a, 0.), rebuild(self.b, self.b, 0.))

    def test_invalid_data(self):
        for w in (np.nan, -.1, 1.1):
            with self.assertRaises(ValueError):
                rebuild(self.a, self.b, w)
        with self.assertRaises(ValueError):
            guide_prior(self.a, self.b[..., 0])