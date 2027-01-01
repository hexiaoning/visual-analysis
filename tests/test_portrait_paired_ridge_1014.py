import unittest
from unittest.mock import patch

import numpy as np

from portrait_paired_ridge_1014 import tone, select, generate, with_padding, prefer_generated


class PairedRidgeTests(unittest.TestCase):
    def test_broad_color(self):
        a = np.full((512, 512, 3), 100, 'uint8')
        b = a+50
        out = tone(a, b)
        self.assertTrue(np.all((out > 100) & (out < 120)))
        np.testing.assert_array_equal(tone(a, a), a)
        with self.assertRaises(ValueError):
            tone(a, b[1:])

    @patch('portrait_paired_ridge_1014.fit', return_value=dict(eye=.8, train=.8))
    @patch('portrait_paired_ridge_1014.edge_strength', return_value=2.)
    @patch('portrait_paired_ridge_1014.distinct_views')
    def test_second_gate(self, views, strength, fit):
        a = np.zeros((512, 512, 3), 'uint8')
        views.return_value = lambda j, k: False
        self.assertEqual(select([a, a], a, a, lambda _: .7)['ids'], [0])
        views.return_value = lambda j, k: True
        self.assertEqual(select([a, a], a, a, lambda _: .7)['ids'], [0, 1])
        self.assertEqual(select([a, a], a, a, lambda _: .1)['ids'], [])
        self.assertEqual(select([a, a+1], a, a, lambda p: p.max())['ids'], [1])

    def test_same_origin(self):
        a = np.zeros((512, 512, 3), 'uint8')
        with self.assertRaises(ValueError):
            generate(a, None, None, [2, 4], None)

    @patch('portrait_pose_detector_1005.crop_points')
    def test_padding_only_for_misses(self, crop):
        crop.return_value = (.62, None)
        self.assertEqual(with_padding(lambda _: .32, None)(None), .32)
        crop.assert_not_called()
        self.assertEqual(with_padding(lambda _: 0., None)(None), .62)
        crop.return_value = None
        self.assertEqual(with_padding(lambda _: 0., None)(None), 0.)

    def test_fallback_is_not_an_extra_appearance(self):
        for picked in [[0], [0, 1]]:
            record = dict(eligible=[True, True], ids=picked)
            self.assertEqual(prefer_generated(record, 1)['ids'], [1])
            self.assertEqual(prefer_generated(record, 2)['ids'], picked)
        self.assertEqual(prefer_generated(dict(eligible=[True, False], ids=[0]), 1)['ids'], [0])