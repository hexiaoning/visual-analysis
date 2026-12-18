import unittest
from unittest.mock import patch

import cv2
import numpy as np

import portrait_warp_boundary as warp
from test_portrait_lip_corners import observe


class WarpBoundaryTest(unittest.TestCase):
    def test_cubic_support(self):
        guide = np.zeros((512, 512, 3), 'u1')
        src = np.full_like(guide, 237)
        transform = cv2.getRotationMatrix2D((255.5, 272.), -2.5, 1.09)
        transform[:, 2] += [4.5, -3.5]
        merged, dist = warp.blend(src, guide, transform)
        self.assertTrue(np.all(merged[dist <= 2.] == 0))
        self.assertTrue(np.all(merged[dist >= 24.] == 237))
        self.assertTrue(np.any((merged > 0) & (merged < 237)))
        self.assertTrue(np.all(src == 237))
        self.assertFalse(guide.any())

    def test_consistent_central_measurements(self):
        raw = np.full((32, 32, 3), 160, 'u1')
        raw[:2] = 25
        raw[:, :2] = 35
        guide = cv2.resize(raw, (512, 512), interpolation=cv2.INTER_NEAREST)
        out, info, old = warp.boundary(raw, guide, lambda x: x)
        self.assertLess(info['new'], info['old'])
        self.assertGreater(info['fraction'], .9)
        self.assertEqual(info['outside'], 368)
        np.testing.assert_array_equal(observe(out), raw)
        self.assertFalse(np.array_equal(old, out))

    def test_same_views_before_blending(self):
        raw = np.random.default_rng(65).integers(40, 200, (32, 32, 3), dtype='u1')
        def restore(pic, _):
            return cv2.resize(pic, (512, 512), interpolation=cv2.INTER_NEAREST)
        with patch('portrait_detail_branches.restore', side_effect=restore):
            before = list(warp.joint.drafts(raw, None, lambda x: x))
            old, _ = warp.zoom(restore(raw, None), lambda x: x)
            np.testing.assert_array_equal(before[2], old)
            variants = list(warp.views(raw, None, lambda x: x))
        self.assertEqual(len(variants), 3)
        for j, (out, cost) in enumerate(variants):
            np.testing.assert_array_equal(observe(out), raw)
            if j < 2:
                self.assertEqual(cost, 0.)

    def test_reject_bad_inputs(self):
        img = np.zeros((512, 512, 3), 'u1')
        with self.assertRaises(ValueError):
            warp.blend(img, img, np.full((2, 3), np.nan))
        with self.assertRaises(ValueError):
            list(warp.views(img, None, None))
        with self.assertRaises(ValueError):
            warp.boundary(np.full((32, 32, 3), 100, 'u1'), img, lambda x: x)
