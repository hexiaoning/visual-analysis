import unittest

import cv2
import numpy as np

from portrait_transition_1078 import transitions, continuous


class Transition(unittest.TestCase):
    def setUp(self):
        self.x = np.full((512, 512, 3), 60, 'uint8')
        self.valid = np.ones((512, 512), 'f')

    def test_flat_and_mask(self):
        self.assertTrue((transitions(self.x, self.valid) == 60).all())
        self.x[:, 256:] = 180
        for pic in transitions(self.x, self.valid*0):
            np.testing.assert_array_equal(pic, self.x)

    def test_width_and_location(self):
        self.x[:, 256:] = 180
        source = cv2.GaussianBlur(self.x, (0, 0), 4.)
        widths = []
        for pic in [source, *transitions(source, self.valid)]:
            line = pic[256, :, 0].astype('i')
            self.assertGreaterEqual(line.min(), 60)
            self.assertLessEqual(line.max(), 180)
            self.assertEqual(np.argmax(line >= 120), 256)
            widths.append(np.count_nonzero((line > 80) & (line < 160)))
        self.assertLess(widths[-1], widths[0])
        self.assertLessEqual(widths[-1], widths[1])

    def test_invalid(self):
        with self.assertRaises(ValueError):
            transitions(self.x, self.valid[:, :2])

    def test_continuous(self):
        self.x[:, 256:] = 180
        source = cv2.GaussianBlur(self.x, (0, 0), 4.)
        self.valid[:128] = 0
        for pic in continuous(source, self.valid):
            np.testing.assert_array_equal(pic[:128], source[:128])
            line = pic[256, :, 0].astype('i')
            self.assertEqual(np.argmax(line >= 120), 256)
            self.assertGreater(line[258]-line[254], int(source[256, 258, 0])-int(source[256, 254, 0]))