import unittest

import cv2
import numpy as np

from portrait_cell_modes_1135 import (inner, separation, alternatives,
                                      mouth_probes, expressions, qualify)
from portrait_feature_fidelity_1051 import camera_for


class CellTests(unittest.TestCase):
    def setUp(self):
        self.obs = np.random.default_rng(1135).integers(60, 190, (32, 32, 3), dtype='uint8')
        self.prior = cv2.resize(self.obs, (512, 512), interpolation=cv2.INTER_CUBIC)
        self.weights = [np.zeros(s, 'f') for s in ((128, 26), 128, (128, 128), 128,
                                                    (64, 128), 64)]

    def test_duplicate(self):
        a = inner(self.prior)
        b = inner(np.roll(self.prior, (2, -2), axis=(0, 1)))
        self.assertAlmostEqual(separation(a, a), 0.)
        self.assertLess(separation(a, b), .25)
        self.assertEqual(separation(a, b), separation(b, a))

    def test_changed_features(self):
        other = self.prior[::-1].copy()
        self.assertGreater(separation(inner(self.prior), inner(other)), .25)

    def test_exact(self):
        for bank in (alternatives(self.obs, self.prior, self.weights),
                     expressions(self.obs, self.prior, self.weights, lambda x: x)):
            self.assertEqual(len(bank), 4)
            for pic in bank:
                np.testing.assert_array_equal(camera_for(self.obs).forward(pic), self.obs)

    def test_invalid(self):
        with self.assertRaises(ValueError):
            mouth_probes(self.obs[:24])
        with self.assertRaises(ValueError):
            qualify(self.obs, [np.zeros_like(self.prior)], None, None, .25)
        with self.assertRaises(ValueError):
            separation(np.array([0]), np.array([0]))