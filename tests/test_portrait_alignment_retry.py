import unittest
from unittest.mock import patch

import numpy as np
import restore_portrait_set as portrait


class AlignmentRetryTest(unittest.TestCase):
    def test_original_pixels(self):
        image = np.random.default_rng(7).integers(0, 256, size=(512, 512, 3), dtype=np.uint8)
        for retry in (False, True):
            with self.subTest(retry=retry):
                responses = ([None] if retry else []) + [(np.eye(2, 3), .8)]
                with patch.object(portrait, "_alignment", side_effect=responses) as detect:
                    crop, info = portrait.align(image, None)
                self.assertEqual(detect.call_count, len(responses))
                self.assertEqual(info["observed_fraction"], 1.)
                self.assertEqual(info["detection_retry"], retry)
                if retry:
                    self.assertFalse(np.array_equal(image, detect.call_args.args[0]))
                np.testing.assert_array_equal(image, crop)

    def test_miss(self):
        with patch.object(portrait, "_alignment", return_value=None) as detect:
            with self.assertRaisesRegex(ValueError, "No face"):
                portrait.align(np.zeros((64, 64, 3), np.uint8), None)
            self.assertEqual(detect.call_count, 2)
