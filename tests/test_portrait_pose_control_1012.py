import unittest

import cv2
import numpy as np
from portrait_pose_control_1012 import align, maps, describe, compare, translated, ANCHORS
from portrait_branches import measured_features


class PoseControlTests(unittest.TestCase):
    def setUp(self):
        self.pts = np.zeros((98, 2), 'f')
        self.pts[60:68], self.pts[68:76] = ANCHORS[:2]
        self.pts[55:60] = ANCHORS[2]
        self.pts[76], self.pts[82] = ANCHORS[3:]
        self.image = np.random.default_rng(1012).integers(0, 256, (512, 512, 3), dtype='uint8')
        self.mask = np.ones((512, 512), 'f')

    def test_identity(self):
        q, valid = align(self.image, self.mask, self.pts)
        np.testing.assert_array_equal(q, self.image)
        self.assertEqual(valid[0, 0], 0)
        self.assertEqual(valid[220, 240], 1)

    def test_translation(self):
        z = np.roll(self.image, 8, axis=1)
        q, valid = align(z, self.mask, self.pts+[8, 0])
        np.testing.assert_array_equal(q[valid == 1], self.image[valid == 1])
        self.assertEqual(valid[300, 508], 0)

    def test_stability(self):
        self.pts[55:60] += [80, -80]
        self.pts[76:83] += [-80, 80]
        q = maps(self.pts)
        a, b = np.diff(q, axis=1)[:-1], np.diff(q, axis=0)[:, :-1]
        self.assertGreater((a[..., 0]*b[..., 1]-a[..., 1]*b[..., 0]).min(), 0.)
        with self.assertRaises(ValueError):
            maps(np.zeros((98, 2)))

    def test_nine_shift_parity(self):
        a = self.image
        b = cv2.GaussianBlur(a, (0, 0), 1.5)
        q = compare(describe(a, self.mask), describe(b, self.mask))
        ref = measured_features([np.roll(b, (dy, dx), axis=(0, 1))
                                 for dx in (0, -2, 2) for dy in (0, -2, 2)], self.mask)
        expected = (ref@measured_features([a], self.mask).T).min()
        self.assertAlmostEqual(q['g'], float(expected), places=5)
        self.assertIsNone(compare(describe(a, self.mask*0), describe(b, self.mask)))

    def test_local_translation(self):
        a = cv2.GaussianBlur(self.image, (0, 0), 1.5)
        b = np.roll(a, (6, -8), axis=(0, 1))
        aa, bb = describe(a, self.mask), describe(b, self.mask)
        moved = translated(bb, aa)
        self.assertEqual(moved['offsets'], [[-8, 6]]*4)
        self.assertTrue(moved['detail'])
        self.assertAlmostEqual(moved['g'], compare(aa, aa)['g'], places=5)
        self.assertAlmostEqual(translated(bb, aa, 0)['g'], compare(bb, aa)['g'], places=5)
        self.assertIsNone(translated(describe(a, self.mask*0), bb))
        with self.assertRaises(ValueError):
            translated(bb, aa, 25)