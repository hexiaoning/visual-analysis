import unittest

import numpy as np

from portrait_preimage import BlockMeanCamera
from portrait_mark_alternatives import alternatives, masks


class MarkTests(unittest.TestCase):
    def setUp(self):
        self.raw = np.full((32, 32, 3), 110, np.uint8)
        self.blank = np.full((512, 512, 3), 110, np.uint8)
        self.camera = BlockMeanCamera(16)

    def mark(self, x, y, value=16):
        target = self.blank.copy()
        target[y:y+7, x:x+7] = value
        return self.camera.project_smooth(self.raw, target)

    def test_unique_contrast_can_be_replaced(self):
        for color in (16, 208):
            target = self.mark(180, 261, color)
            original = target.copy()
            for mode in (True, False):
                answers = list(alternatives(self.raw, [target, self.blank, self.blank], compact=mode))
                self.assertEqual(len(answers), 3)
                self.assertEqual(len(answers[0][1]), 1)
                self.assertEqual(answers[0][1][0]['peer'], 1)
                self.assertLess(abs(int(answers[0][0][264, 183, 0])-110), 30)
                self.assertTrue(self.camera.contains(self.raw, answers[0][0]))
                np.testing.assert_array_equal(answers[1][0], self.blank)
                np.testing.assert_array_equal(target, original)

    def test_shared_and_exterior_marks(self):
        a = self.mark(200, 245)
        b = self.mark(200, 245)
        other = self.mark(460, 464)
        self.assertTrue(all(not boxes for _, boxes in masks([a, b, other, self.blank, self.blank])))

    def test_input_errors(self):
        with self.assertRaises(ValueError):
            masks([self.blank])
        with self.assertRaises(ValueError):
            masks([self.blank]*4, compact=1)
        with self.assertRaises(ValueError):
            list(alternatives(self.raw, [self.blank, self.blank, self.blank*0]))
