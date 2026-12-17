import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np

import portrait_expression_modes as expression
import portrait_motion_candidates as entry


class ExpressionTests(unittest.TestCase):
    def test_profile_sees_signed_position_and_opening(self):
        a = np.zeros((128, 256), np.float32)
        for x in (64, 192):
            cv2.circle(a, (x-7, 80), 9, -20., -1)
        b = expression.profile(a, True)
        reverse = expression.profile(a[:, ::-1], True)
        self.assertLess(b[0], 0.)
        self.assertGreater(reverse[0], 0.)
        self.assertGreater(reverse[10], 0.)
        mouth = np.zeros((128, 192), np.float32)
        cv2.ellipse(mouth, (96, 79), (30, 4), 0, 0, 360, 24., -1)
        narrow = expression.profile(mouth, False)
        cv2.ellipse(mouth, (96, 79), (30, 13), 0, 0, 360, 24., -1)
        self.assertGreater(expression.profile(mouth, False)[7], narrow[7])
        with self.assertRaises(ValueError):
            expression.profile(mouth, True)

    def test_joint_plan_respects_budget_and_duplicate_states(self):
        rows = [(0., None, 0.)]*3
        d = np.ones((3, 3))-np.eye(3)
        parts = [(rows, d)]*2
        ids = expression.plan(parts)
        self.assertEqual(len(ids), 4)
        self.assertEqual(len(set(ids)), 4)
        self.assertNotIn((0, 0), ids)
        self.assertEqual(expression.plan([(rows, d*0)]*2), [])
        with self.assertRaises(ValueError):
            expression.plan(parts, 0)

    def test_uninformative_bank_keeps_center(self):
        blank = np.full((512, 512, 3), 110, np.uint8)
        bank = Mock()
        bank.modes.return_value = []
        for side in (16, 32):
            raw = blank[:side, :side]
            got = entry._generate(raw, blank, 1., bank, None, None, 'expression', False)
            self.assertEqual([i for i, pic, e in got], [0])
            with self.assertRaises(ValueError):
                list(expression.drafts(raw, blank+1, bank))

    def test_both_passes_contribute_to_error(self):
        image = np.zeros((512, 512, 3), np.uint8)
        with (patch.object(expression, 'drafts', return_value=[(image, 3.)]),
              patch.object(expression.polish, 'refine', return_value=[(image, 4.)])):
            output = list(expression.render(None, image, None, None, None))
        self.assertEqual(output[0][-1], 5.)
