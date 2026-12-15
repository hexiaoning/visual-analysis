import unittest

import cv2
import numpy as np

from portrait_screen_hypotheses import candidates, expose, replay


class ScreenHypothesesTests(unittest.TestCase):
    def test_validate_aligned_inputs(self):
        image = np.zeros((512, 512, 3), np.uint8)
        for bad in (image[1:], image[:, :, 0], image.astype(np.float32), None):
            with self.assertRaises(ValueError):
                list(candidates(bad))
            with self.assertRaises(ValueError):
                expose(bad)
            with self.assertRaises(ValueError):
                replay(image, bad)
        with self.assertRaises(ValueError):
            expose(image, 0)

    def test_blank_has_no_supported_structure(self):
        image = np.full((512, 512, 3), 128, np.uint8)
        for _, variant in candidates(image):
            np.testing.assert_array_equal(image, variant)
        with np.errstate(all="raise"):
            fit, metrics = replay(image, image)
        np.testing.assert_array_equal(image, fit)
        self.assertEqual(metrics["sigma"], 0)
        self.assertAlmostEqual(metrics["detail"], 0., places=4)
        self.assertAlmostEqual(metrics["correlation"], 0.)

    def test_replay_recovers_known_scale(self):
        # Use multiple spatial frequencies so scale is identifiable.
        pattern = np.zeros((512, 512, 3), np.uint8)
        for pos, radius in [(215, 9), (274, 30), (325, 13)]:
            cv2.circle(pattern, (pos, 270), radius, (255, 240, 200), -1)
        observed = cv2.GaussianBlur(pattern.astype(np.float32), (0, 0), 5.)
        fitted, stats = replay(np.uint8(np.rint(observed)), pattern)
        self.assertEqual(stats["sigma"], 5)
        self.assertGreater(stats["correlation"], .999)
        self.assertGreater(stats["detail"], 0.)
        self.assertLess(np.abs(fitted.astype(float)-observed).mean(), 1.)

    def test_scales_preserve_input_and_shape(self):
        image = np.random.default_rng(11).integers(256, size=(512, 512, 3), dtype=np.uint8)
        original = image.copy()
        scales = dict(candidates(image))
        self.assertEqual(list(scales), ["transport", "structure", "gentle", "broad", "soft"])
        self.assertEqual(len({x.tobytes() for x in scales.values()}), 5)
        for variant in [*scales.values(), expose(image), expose(image, 72)]:
            self.assertEqual(variant.shape, image.shape)
            self.assertEqual(variant.dtype, np.uint8)
            self.assertFalse(np.shares_memory(variant, image))
        np.testing.assert_array_equal(expose(image), expose(image, 48))
        np.testing.assert_array_equal(original, image)
