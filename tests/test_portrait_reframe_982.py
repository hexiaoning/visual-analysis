import unittest

import cv2
import numpy as np

from portrait_reframe_982 import decode_views, face_only, pack, shadows, transform


class ReframeTest(unittest.TestCase):
    def test_inverse(self):
        points = np.float32([[[192, 240], [318, 240], [256, 370]]])
        mat = transform(5., 1.09, 11, -6)
        result = cv2.transform(cv2.transform(points, mat), cv2.invertAffineTransform(mat))
        np.testing.assert_allclose(result, points, atol=.0001)

    def test_preserved_margins(self):
        src = np.full((512, 512, 3), 50, 'uint8')
        y = face_only(src, 255-src)
        np.testing.assert_array_equal(y[:, :48], src[:, :48])
        np.testing.assert_array_equal(y[:, -48:], src[:, -48:])
        np.testing.assert_array_equal(y[240, 192], 205)

    def test_shadows(self):
        x = np.full((512, 512, 3), 32, 'uint8')
        self.assertGreater(shadows(x).mean(), 32)
        np.testing.assert_array_equal(shadows(255-x), 255-x)

    def test_coverage_first(self):
        scores = [0, .9, .6, .7]
        self.assertEqual(pack([1, 2, 3], scores, lambda i, j: i == 2), [3, 2])
        self.assertEqual(pack([1, 2, 3], scores, lambda i, j: False), [1])
        self.assertEqual(pack([], [], None), [])

    def test_sample_count(self):
        x = np.full((512, 512, 3), 140, 'uint8')
        source, views = decode_views(x, lambda q: q)
        np.testing.assert_array_equal(source, x)
        np.testing.assert_array_equal(views, np.stack([x]*4))
        with self.assertRaises(ValueError):
            decode_views(x[:64], lambda q: q)