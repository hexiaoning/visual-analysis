import unittest

import numpy as np
from portrait_pose_detector_1005 import ANCHORS, decode
from portrait_pose_parts_1005 import regions, warp, render


class PoseTest(unittest.TestCase):
    def test_decode(self):
        z = [np.zeros(1, 'f') for _ in range(6)]+[np.zeros((1, 10), 'f') for _ in range(3)]
        z[1][0] = .8
        z[7] = ANCHORS.reshape(1, 10)/16
        self.assertIsNone(decode(z, np.float32([[1, 0, 300], [0, 1, 0]])))
        np.testing.assert_allclose(decode(z, np.eye(2, 3))[1], ANCHORS)

    def test_follow(self):
        a = regions(ANCHORS)
        b = regions(ANCHORS+[10, -6])
        np.testing.assert_array_equal(a[:, 6:, :-10]<1., b[:, :-6, 10:]<1.)

    def test_warp_direction(self):
        q = np.zeros((512, 512, 3), 'uint8')
        q[308:320, 261:272] = 255
        p = ANCHORS.copy()
        p[2, 0] += 10
        self.assertGreater(warp(q, p, ANCHORS)[314, 257, 0], 200)

    def test_flat(self):
        pic = np.full((512, 512, 3), 145, 'uint8')
        for q in render(pic, pic, ANCHORS, ANCHORS):
            np.testing.assert_array_equal(q, pic)

    def test_invalid(self):
        with self.assertRaises(ValueError):
            regions(np.zeros((5, 2)))
        with self.assertRaises(ValueError):
            warp(np.zeros((512, 512, 3), 'uint8'), ANCHORS, np.full((5, 2), np.nan))