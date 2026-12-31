import unittest

import cv2
import numpy as np

from portrait_motion_inverse import inverse_detail, offset, structural_band, translate


class MotionInverseTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(827)
        self.image = rng.integers(32, 224, (512, 512, 3), dtype=np.uint8)

    def test_offset_sign_and_outer_mask(self):
        a = structural_band(self.image)
        b = structural_band(translate(self.image, (6, -7)))
        np.testing.assert_allclose(offset(a, b), (6, -7), atol=.1)
        b[185:270, 135:365] = 0
        np.testing.assert_allclose(offset(a, b, outer=True), (6, -7), atol=.1)

    def test_no_motion_or_unusable_match(self):
        a = np.zeros((512, 512), dtype=np.float32)
        for outer in (True, False):
            self.assertEqual(offset(a, a, outer=outer), (0., 0.))
        delta = inverse_detail(self.image, [(3, -2)]*4)
        self.assertLess(np.max(abs(delta)), 1e-6)

    def test_reversal_and_translation_invariance(self):
        path = np.array([[-6, 2], [0, 1], [3, -1], [5, 0]])
        d = inverse_detail(self.image, path)
        self.assertLessEqual(np.max(abs(d)), 18.)
        np.testing.assert_allclose(d, inverse_detail(self.image, path[::-1]+2), atol=1e-5)

    def test_known_shutter_reduces_error(self):
        source = cv2.GaussianBlur(self.image, (0, 0), 2.).astype(np.float32)
        path = [(-3, 0), (-1, 0), (1, 0), (3, 0)]
        blurred = sum(translate(source, p)*w for p, w in zip(path, [1, 2, 2, 1]))/6
        raw = np.rint(blurred).astype(np.uint8)
        y = cv2.cvtColor(raw, cv2.COLOR_BGR2GRAY).astype(float)
        target = cv2.cvtColor(source, cv2.COLOR_BGR2GRAY)
        error = (y-target)[64:-64, 64:-64]
        delta = inverse_detail(raw, path)[64:-64, 64:-64]
        self.assertLess(np.mean((error+delta)**2), np.mean(error**2))

    def test_invalid_paths(self):
        for bad in [np.zeros((3, 2)), np.full((4, 2), np.nan), np.full((4, 2), 25)]:
            with self.assertRaises(ValueError):
                inverse_detail(self.image, bad)
