import unittest

import numpy as np
import cv2

import portrait_eyelid_support as lids
from portrait_preimage import BlockMeanCamera


class LidTests(unittest.TestCase):
    def setUp(self):
        self.points = np.zeros((98, 2), np.float32)
        self.pic = np.full((512, 512, 3), 170, 'u1')
        contour = np.float32([[-32, 0], [-22, -8], [0, -12], [21, -9],
                              [32, 0], [21, 7], [0, 10], [-22, 7]])
        for i, x in ((60, 192), (68, 320)):
            self.points[i:i+8] = contour+[x, 230]
            cv2.ellipse(self.pic, (x, 230), (32, 11), 0., 0., 360., (215,)*3, -1)
            cv2.circle(self.pic, (x, 230), 10, (50,)*3, -1)
            cv2.line(self.pic, (x-20, 221), (x+20, 221), (38,)*3, 2)
        self.camera = BlockMeanCamera(16)
        self.raw = self.camera.forward(self.pic)
        self.template = lids.train_open([(self.pic, self.points[60:76])]*12)

    def test_both_proposals_respect_measured_pixels(self):
        before = self.pic.copy()
        closed, opened = lids.variants(self.raw, self.pic, self.points, self.template)
        self.assertFalse(np.array_equal(closed, opened))
        for pic in (closed, opened):
            self.assertTrue(self.camera.contains(self.raw, pic))
            np.testing.assert_array_equal(pic[320:], before[320:])
            np.testing.assert_array_equal(pic[:, :112], before[:, :112])
        np.testing.assert_array_equal(self.pic, before)

    def test_eyelid_seam_suppresses_iris_without_flattening_entire_eye(self):
        gray = lids._gray(self.pic)
        left = gray+lids._edit(gray, self.points[60:68], self.template, 'blink', False)
        self.assertGreater(left[226:230, 188:196].mean(), gray[226:230, 188:196].mean()+40.)
        self.assertGreater(left[230:246, 180:205].std(), 10.)
        np.testing.assert_array_equal(left[:, 260:], gray[:, 260:])

    def test_open_template_rejects_insufficient_or_flat_inputs(self):
        with self.assertRaises(ValueError):
            lids.train_open([(self.pic, self.points[60:76])]*11)
        with self.assertRaises(ValueError):
            lids.train_open([(np.zeros_like(self.pic), self.points[60:76])]*16)
        self.assertEqual(self.template.shape, (81, 97))
        self.assertLessEqual(np.abs(self.template).max(), 3.)
        self.assertEqual(self.template.dtype, np.float32)

    def test_robust_pooling(self):
        samples = [(self.pic, self.points[60:76])]*15
        noisy = np.random.default_rng(724).integers(0, 256, self.pic.shape, dtype=np.uint8)
        template = lids.train_open(samples+[(noisy, self.points[60:76])])
        np.testing.assert_allclose(self.template, template, atol=1e-5)

    def test_invalid_parameter_is_not_a_skipped_eye(self):
        for template in (self.template[1:], self.template.astype('d'),
                         self.template*np.nan, self.template*5.):
            with self.assertRaises(ValueError) as err:
                list(lids.variants(self.raw, self.pic, self.points, template))
            self.assertNotIsInstance(err.exception, lids.UnsupportedGeometry)
        with self.assertRaises(ValueError):
            list(lids.variants(self.raw+1, self.pic, self.points, self.template))

    def test_crossed_landmarks_rejected(self):
        pts = self.points.copy()
        pts[[61, 62]] = pts[[62, 61]]
        with self.assertRaises(lids.UnsupportedGeometry):
            list(lids.variants(self.raw, self.pic, pts, self.template))
        pts[64] = pts[60]
        with self.assertRaises(lids.UnsupportedGeometry):
            list(lids.variants(self.raw, self.pic, pts, self.template))

    def test_color_closure_preserves_other_regions_and_replay(self):
        original = self.pic.copy()
        pic = lids.closure(self.raw, self.pic, self.points)
        self.assertTrue(self.camera.contains(self.raw, pic))
        self.assertFalse(np.array_equal(pic, original))
        np.testing.assert_array_equal(self.pic, original)
        np.testing.assert_array_equal(pic[320:], original[320:])
        with self.assertRaises(ValueError):
            lids.closure(self.raw, self.pic, self.points[:68])

    def test_add_only_a_coherent_bilateral_closure(self):
        pts = self.points.copy()
        pts[76] = [202, 355]
        pts[82] = [310, 355]
        pts[[61, 62, 63, 65, 66, 67, 69, 70, 71, 73, 74, 75], 1] = [225]*3+[235]*3+[225]*3+[235]*3
        marks = np.repeat(pts[None], 31, axis=0)
        graph = dict(diagnostics=[dict(eligible=True) for _ in marks],
                     edges=~np.eye(31, dtype=bool))
        self.assertEqual(lids.retain_blink(graph, marks, [0, 4]), [0, 4])
        marks[27, 60:68, 1] = 230
        self.assertEqual(lids.retain_blink(graph, marks, [0, 4]), [0, 4])
        marks[27, 68:76, 1] = 230
        self.assertEqual(lids.retain_blink(graph, marks, [0, 4]), [0, 4, 27])
        graph['edges'][27, 0] = False
        self.assertEqual(lids.retain_blink(graph, marks, [0, 4]), [0, 4])
        graph['edges'][27, 0] = True
        graph['diagnostics'][27]['eligible'] = False
        self.assertEqual(lids.retain_blink(graph, marks, [0, 4]), [0, 4])
