import unittest

import cv2
import numpy as np

from portrait_screen_alignment import align_screen, padded_transform


class ScreenAlignmentTests(unittest.TestCase):
    @staticmethod
    def closeup(view, offset=0., score=.85):
        margin = (view.shape[1] - 512) // 2
        if margin not in (128, 256):
            raise ValueError("No face could be aligned.")
        shift = offset if margin == 256 else 0.
        return None, dict(score=score, source_to_face=[
            [1., 0., -margin+shift], [0., 1., -margin]])

    def test_confirmed_closeup_resamples_the_source_once(self):
        image = np.random.default_rng(17).integers(0, 256, (320, 320, 3), dtype=np.uint8)
        with self.assertRaisesRegex(ValueError, 'tested scales'):
            align_screen(image, self.closeup)
        crop, info = align_screen(image, self.closeup, allow_closeup=True)
        self.assertTrue(info["padded"])
        self.assertEqual(info["detection_size"], [768, 768])
        matrix = np.array([[1.6, 0., .3], [0., 1.6, .3]])
        np.testing.assert_allclose(info["source_to_face"], matrix)
        np.testing.assert_array_equal(crop, cv2.warpAffine(
            image, matrix, (512, 512), borderMode=cv2.BORDER_REFLECT_101))

    def test_closeup_requires_two_strong_consistent_detections(self):
        image = np.zeros((512, 512, 3), np.uint8)
        for score, offset in [(.69, 0.), (np.nan, 0.), (.9, 26.)]:
            with self.subTest(score=score, offset=offset):
                def detector(view):
                    return self.closeup(view, offset, score if len(view) == 1024 else .9)
                self.assertIsNone(padded_transform(image, detector))
        def partial(view):
            if len(view) == 1024:
                raise ValueError('No face could be aligned.')
            return self.closeup(view)
        self.assertIsNone(padded_transform(image, partial))

    def test_closeup_rejects_inconsistent_rotation_even_with_the_same_center(self):
        def twisted(view):
            _, info = self.closeup(view)
            if len(view) == 1024:
                m = cv2.getRotationMatrix2D((512., 512.), 15., 1.)
                m[:, 2] -= 256.
                info["source_to_face"] = m
            return None, info
        self.assertIsNone(padded_transform(np.zeros((512, 512, 3), np.uint8), twisted))

    def test_closeup_propagates_detector_errors_and_skips_wide_frames(self):
        def failure(view):
            raise ValueError('Invalid output')
        with self.assertRaisesRegex(ValueError, 'Invalid output'):
            padded_transform(np.zeros((512, 512, 3), np.uint8), failure)
        self.assertIsNone(padded_transform(np.zeros((512, 1024, 3), np.uint8), failure))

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
