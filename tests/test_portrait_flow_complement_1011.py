import unittest
from unittest.mock import patch

import cv2
import numpy as np

from portrait_camera_979 import condition
from portrait_flow_complement_1011 import guide, flow_pair, supplement


class FlowTests(unittest.TestCase):
    def test_flat_disagreement(self):
        raw = np.full((512, 512, 3), 128, np.uint8)
        first = raw.copy()
        first[:, :230] = 60
        np.testing.assert_array_equal(guide(raw, first, 255-first), condition(raw, False))
        with self.assertRaises(ValueError):
            guide(raw, raw, first[:, :230])

    def test_mirror_geometry(self):
        raw = np.full((512, 512, 3), 130, np.uint8)
        prior = raw.copy()
        prior[200:300, 130:195] = 0
        calls = []

        def decoder(image):
            calls.append(image)
            return image.copy()

        a, b = flow_pair(raw, prior, prior, decoder)
        np.testing.assert_array_equal(a, condition(raw, False))
        np.testing.assert_array_equal(b, guide(raw, prior, prior))
        np.testing.assert_array_equal(calls[1], cv2.flip(b, 1))
        self.assertGreater(np.abs(a.astype(int)-b).max(), 10)

    @patch('portrait_retain_anchor.distinct_views')
    @patch('portrait_guided_phase.edge_strength', return_value=2.)
    @patch('portrait_echo_1008.fit', return_value=dict(eye=.7, train=.8))
    def test_preserve_and_suppress(self, fit, strength, views):
        bank = np.zeros((6, 512, 512, 3), np.uint8)
        views.return_value = lambda i, j: j != 4
        for old, expected in [([1], [4]), ([2], [2, 4]), ([2, 3], [2, 3, 4])]:
            self.assertEqual(supplement(bank, bank[0], old, lambda _: .9)['ids'], expected)
            self.assertEqual(supplement(bank, bank[0], old, lambda _: 0.)['ids'], old)
        views.return_value = lambda i, j: False
        self.assertEqual(supplement(bank, bank[0], [2], lambda _: .9)['ids'], [2])
        with self.assertRaises(ValueError):
            supplement(bank, bank[0], [2, 4], lambda _: .9)