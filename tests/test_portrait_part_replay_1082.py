import unittest
import cv2
import numpy as np
from portrait_part_replay_1082 import modes, views


class PartReplay(unittest.TestCase):
    def test_translation_and_opening(self):
        x = np.random.default_rng(99).normal(120, 25, (192, 224)).astype('f')
        z = cv2.warpAffine(x, np.array([[1., 0., 5.], [0., .72, 96*.28-3]]),
                           (224, 192), flags=cv2.INTER_CUBIC)
        best, alt = modes(z, x, np.zeros(2), 48, (.72, 1., 1.32))
        self.assertEqual(best[:3], (5, -3, .72))
        self.assertGreaterEqual(alt[3], best[3]-.035)

    def test_no_evidence(self):
        x = np.zeros((192, 224), 'f')
        self.assertEqual(modes(x, x, np.zeros(2), 48, (1.,)), [(0, 0, 1., 0.)]*2)

    def test_local_only(self):
        x = np.random.default_rng(44).integers(256, size=(512, 512, 3), dtype='uint8')
        bank, parts = views(np.roll(x, 4, axis=0), x)
        self.assertEqual(len(parts), 4)
        self.assertEqual(len(bank), 3)
        for z in bank:
            np.testing.assert_array_equal(z[:180], x[:180])
            np.testing.assert_array_equal(z[430:], x[430:])
        with self.assertRaises(ValueError):
            views(x, x[:, :-1])