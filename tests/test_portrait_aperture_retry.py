import unittest

import cv2
import numpy as np

import portrait_aperture_retry as retry
import portrait_stationary_refine as refine


class RetryTest(unittest.TestCase):
    def setUp(self):
        self.image = np.random.default_rng(25).integers(20, 215, (96, 96, 3), dtype=np.uint8)
        self.raw = cv2.GaussianBlur(self.image, (9, 9), 2.)
        self.x = self.image.astype(np.float32)/255.

    def proposal(self, replay):
        return refine.Proposal("disk", self.x, np.zeros_like(self.x), replay, lambda: self.x)

    def test_first_replayable_index_and_pixels(self):
        calls = []
        def make(i, radius):
            calls.append(radius)
            return self.proposal(lambda x: (.001, .05 if i < 3 else .01))
        selection = retry.retry(self.raw, make, lambda *_: self.fail(), .18)
        self.assertEqual(calls, list(retry.RADII[:4]))
        self.assertEqual(selection.camera, 3)
        self.assertEqual(len(selection.retained), 1)
        np.testing.assert_array_equal(selection.retained[0].pixels, self.image)

    def test_no_valid_aperture(self):
        make = lambda *_: self.proposal(lambda x: (.00551, .01))
        self.assertIsNone(retry.retry(self.raw, make, lambda *_: self.fail(), .19))

    def test_raw_copy_is_rejected(self):
        anchor = self.raw.astype(np.float32)/255.
        def make(*args):
            return refine.Proposal("disk", anchor, np.zeros_like(anchor),
                                   lambda x: (0., 0.), lambda: anchor)
        self.assertIsNone(retry.retry(self.raw, make, lambda *_: self.fail(), .19))

    def test_wrong_support(self):
        make = lambda *_: refine.Proposal("motion", self.x, self.x, None, None)
        with self.assertRaises(ValueError):
            retry.retry(self.raw, make, None, .19)
        for x in (self.raw[:-1], self.raw[:, :, 0], self.x):
            with self.assertRaises(ValueError):
                retry.retry(x, lambda *_: self.fail(), None, .19)
