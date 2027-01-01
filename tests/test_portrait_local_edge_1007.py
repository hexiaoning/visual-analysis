import unittest

import cv2
import numpy as np

from portrait_local_edge_1007 import normals, proposals


class EdgeTests(unittest.TestCase):
    def test_no_edge(self):
        flat = np.full((512, 512, 3), 125, np.uint8)
        self.assertFalse(normals(flat).any())
        with self.assertRaises(ValueError):
            normals(flat[..., 0])

    def test_step(self):
        im = np.zeros((512, 512, 3), np.uint8)
        im[:, 256:] = 200
        im = cv2.GaussianBlur(im, (0, 0), 3.)
        flow = normals(im)
        self.assertLess(flow[200, 254, 0], 0)
        self.assertGreater(flow[200, 257, 0], 0)
        self.assertLessEqual(np.linalg.norm(flow, axis=2).max(), 1.)
        np.testing.assert_allclose(flow, normals(255-im), atol=.0001)
        p = np.zeros((98, 2), 'f')
        p[60:68], p[68:76] = (180, 220), (332, 220)
        p[55:60], p[76], p[82] = (256, 280), (210, 340), (302, 340)
        out, = proposals(im, im, [], p)
        self.assertGreater(out[280, 257, 0], im[280, 257, 0])
        np.testing.assert_array_equal(out[0], im[0])