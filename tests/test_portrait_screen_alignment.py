import unittest

import cv2
import numpy as np

from portrait_screen_alignment import align_screen


class ScreenAlignmentTests(unittest.TestCase):
    def test_direct_detection_does_not_filter_input(self):
        image = np.full((490, 400, 3), 40, np.uint8)
        aligned = image[:100, :100]
        def detector(view):
            self.assertIs(image, view)
            return aligned, {"score": .55}
        crop, info = align_screen(image, detector)
        self.assertIs(crop, aligned)
        self.assertEqual(info, dict(score=.55, detection_size=[400, 490]))

    def test_reduced_detection_uses_original_pixels_and_half_pixel_mapping(self):
        image = np.random.default_rng(12).integers(0, 256, (787, 777, 3), dtype=np.uint8)
        def detector(view):
            if max(view.shape) > 384:
                raise ValueError("No face could be aligned.")
            self.assertEqual(view.shape, (384, 379, 3))
            return np.zeros((512, 512, 3), np.uint8), dict(
                score=.72, source_to_face=[[1.5, .2, 3], [-.2, 1.5, 4]])
        crop, info = align_screen(image, detector)
        M = np.array(info['source_to_face'])
        for x, y in [(0., 0.), (433., 311.), (776., 786.)]:
            u = (x+.5)*379/777-.5
            v = (y+.5)*384/787-.5
            np.testing.assert_allclose(M@[x, y, 1], [1.5*u+.2*v+3, -.2*u+1.5*v+4])
        self.assertTrue(np.any(crop))
        np.testing.assert_array_equal(crop, cv2.warpAffine(
            image, M, (512, 512), borderMode=cv2.BORDER_REFLECT_101))

    def test_no_enlargement_on_miss(self):
        seen = []
        def miss(view):
            seen.append(view.shape[:2])
            raise ValueError("No face could be aligned.")
        with self.assertRaisesRegex(ValueError, "tested scales"):
            align_screen(np.zeros((80, 192, 3), np.uint8), miss)
        self.assertEqual(seen, [(80, 192), (53, 128)])

    def test_invalid_model_error_propagates(self):
        def failure(view):
            raise ValueError("Invalid output")
        with self.assertRaisesRegex(ValueError, "Invalid output"):
            align_screen(np.zeros((480, 640, 3), np.uint8), failure)
