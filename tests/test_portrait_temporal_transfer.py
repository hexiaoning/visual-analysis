import unittest

import cv2
import numpy as np

from portrait_temporal_transfer import agreement, transfer, transport


class TemporalTransferTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.a = np.zeros((512, 512, 3), np.uint8)
        cls.a[:, 256:] = 200
        cls.b = cv2.GaussianBlur(cls.a, (0, 0), 4.)
        cls.w = np.ones((512, 512), np.float32)

    def test_identity(self):
        mapped, w = transport(self.b, self.b)
        np.testing.assert_array_equal(mapped, self.b)
        self.assertGreater(w.min(), .99)

    def test_no_trust(self):
        np.testing.assert_array_equal(transfer(self.a, self.b, self.w*0), self.b)
        np.testing.assert_array_equal(transfer(self.a, self.b, self.w, 0), self.b)

    def test_polarity(self):
        x = self.a[:, :, 0].astype('f')
        for y in (-x, x.T, x*0):
            self.assertEqual(agreement(x, y, 2.).max(), 0.)

    def test_edge(self):
        out = transfer(self.a, self.b, self.w)
        self.assertGreater(out[256, 256, 0], self.b[256, 256, 0])
        self.assertLessEqual(cv2.absdiff(out, self.b).max(), 48)

    def test_invalid(self):
        with self.assertRaises(ValueError):
            transport(self.a[1:], self.b)
        for w in (self.w*np.nan, self.w*2, -self.w):
            with self.assertRaises(ValueError):
                transfer(self.a, self.b, w)