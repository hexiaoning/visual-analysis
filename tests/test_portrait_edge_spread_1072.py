import unittest

import cv2
import numpy as np

from portrait_edge_spread_1072 import depth, lengths


class EdgeSpread(unittest.TestCase):
    def setUp(self):
        self.pic = np.zeros((512, 512, 3), 'uint8')
        self.valid = np.ones((512, 512), 'f')

    def test_no_edges(self):
        self.assertEqual(lengths(self.pic, self.valid, [1, 0]), (None, None))
        with self.assertRaises(ValueError):
            lengths(self.pic, self.valid, [0, 0])

    def test_projection(self):
        self.pic[:, 80:256] = 210
        for n in (9, 21, 33):
            y = cv2.blur(cv2.GaussianBlur(self.pic, (0, 0), 1.5), (n, 1))
            widths = lengths(y, self.valid, [1, 0])
            for width in widths:
                self.assertAlmostEqual(width, n, delta=2)
            self.assertEqual(widths, lengths(y, self.valid, [-1, 0]))
            self.assertEqual(lengths(y, self.valid, [0, 1]), (None, None))
            self.assertEqual(lengths(y, self.valid*0, [1, 0]), (None, None))

    def test_shape(self):
        z = depth()
        self.assertGreater(z[313, 256], z[238, 170])
        self.assertGreater(z[238, 170], z[238, 50])