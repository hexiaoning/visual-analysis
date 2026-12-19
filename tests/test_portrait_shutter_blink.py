import unittest

import cv2
import numpy as np

import portrait_shutter_blink as blink


class BlinkTests(unittest.TestCase):
    def setUp(self):
        self.pic = np.full((512, 512, 3), 110, np.uint8)
        self.p = np.zeros((98, 2), np.float32)
        self.gaps = np.array([[3., 3., 9.], [3., 4., 9.]])
        for start, x in ((60, 193), (68, 319)):
            self.p[start:start+8] = np.array([
                [-32, 0], [-16, -2], [0, -3], [16, -2],
                [32, 0], [16, 2], [0, 3], [-16, 2]])+[x, 240]
            cv2.line(self.pic, (x-32, 240), (x+32, 240), (50, 50, 50), 2)

    def test_each_eye_and_crop_required(self):
        evidence = blink.lid_evidence(self.pic, self.p)
        self.assertTrue(blink.closed_state(self.gaps, evidence))
        self.gaps[1, 1] = 8.
        self.assertFalse(blink.closed_state(self.gaps, evidence))
        self.assertFalse(blink.closed_state(None, evidence))

    def test_blank_and_black_patch(self):
        for level in (110, 0):
            self.pic[224:257, 279:360] = level
            self.assertFalse(blink.closed_state(self.gaps, blink.lid_evidence(self.pic, self.p)))

    def test_draft_preserves_parent(self):
        backup = self.pic.copy()
        draft = blink.lids.closed_draft(self.pic, self.p)
        np.testing.assert_array_equal(self.pic, backup)
        np.testing.assert_array_equal(draft[300:], backup[300:])
        self.assertFalse(np.array_equal(draft, backup))

    def test_invalid(self):
        self.p[60, 1] = np.nan
        with self.assertRaises(ValueError):
            blink.lid_evidence(self.pic, self.p)
        with self.assertRaises(ValueError):
            blink.lids.closed_draft(self.pic, self.p)

    def test_detail_transfer(self):
        guide = np.empty_like(self.pic)
        guide[:] = (75, 100, 130)
        flat = np.full_like(self.pic, 165)
        np.testing.assert_array_equal(blink.carry_detail(guide, flat), guide)
        result = blink.carry_detail(guide, self.pic)
        self.assertLess(result[240, 193, 1], guide[240, 193, 1])
        np.testing.assert_array_equal(result[300:], guide[300:])
        np.testing.assert_array_equal(result[:, :, 2]-result[:, :, 1], 30)
        with self.assertRaises(ValueError):
            blink.carry_detail(guide, flat[:, :300])
