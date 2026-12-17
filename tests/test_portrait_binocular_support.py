import unittest

import cv2
import numpy as np

import portrait_binocular_support as eyes


class BinocularSupportTests(unittest.TestCase):
    def setUp(self):
        self.camera = eyes.joint.BlockMeanCamera(16)
        self.center = np.full((512, 512, 3), 120, np.uint8)
        self.raw = self.camera.forward(self.center)
        self.alt = self.center.copy()
        cv2.circle(self.alt, (190, 240), 9, (10, 20, 30), -1)
        cv2.circle(self.alt, (319, 240), 9, (10, 20, 30), -1)
        cv2.line(self.alt, (225, 373), (287, 377), (48, 50, 100), 4)
        self.alt = self.camera.project_smooth(self.raw, self.alt)

    def test_one_view_cannot_confirm_itself(self):
        def first(n):
            pictures = [self.center]+[self.alt]*n+[self.center]*(8-n)
            return next(eyes._agreement(pictures, False))[240-168, 190-112]
        self.assertAlmostEqual(first(2), 0., delta=1.e-5)
        self.assertAlmostEqual(first(4), 0., delta=1.e-5)
        self.assertGreater(first(5), .8)

    def test_protect_eyes_keep_mouth_and_replay_cost(self):
        variants = [(self.alt, 2.)]*2+[(self.center, 1.)]*6
        rows = list(eyes.render(self.raw, self.center, variants))
        self.assertEqual(len(rows), 8)
        for (pic, e), (original, old) in zip(rows, variants):
            self.assertTrue(self.camera.contains(self.raw, pic))
            self.assertGreaterEqual(e, old)
            np.testing.assert_array_equal(pic[352:], original[352:])
        self.assertLess(abs(float(rows[0][0][240, 190, 0])-120.), 10.)
        self.assertGreater(abs(float(self.alt[240, 190, 0])-120.), 25.)

    def test_reject_wrong_observation_and_malformed_set(self):
        for pool in [[(self.alt, 1.)]*7, [(self.alt, np.nan)]*8, [(self.center+1, 0.)]*8]:
            with self.assertRaises(ValueError):
                list(eyes.render(self.raw, self.center, pool))
