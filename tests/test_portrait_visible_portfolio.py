import unittest

import numpy as np

from portrait_grid_exposure import UNITS
from portrait_visible_portfolio import Hypothesis, first_pair, select


class PortfolioTests(unittest.TestCase):
    def setUp(self):
        self.raw = np.full((5, 7, 3), 124, dtype=np.uint8)
        self.shutter = np.full((4, 1, 1), UNITS, dtype=np.int64)
        self.group = [Hypothesis(self.raw+i, self.shutter, "joint", j, .001, .005)
                      for j, i in enumerate((1, 2))]
        self.fits = np.ones((2, 4, 3))

    def test_requires_same_feature_and_bidirectional_difference(self):
        key = (512, 'eye-left')
        for other, expected in [({key: .24}, 2), ({key: .19}, 1), ({key: .10}, 1),
                                ({(512, 'eye-right'): .25}, 1), ({(128, 'eye-left'): .21}, 1),
                                ({key: np.nan}, 1), ({}, 1)]:
            def compare(a, b):
                data = {key: .22} if a is self.group[0].pixels else other
                return {**data, (512, 'whole'): .5}
            kept, gaps = select(self.group, compare, .19)
            self.assertEqual(len(kept), expected)
            self.assertIs(kept[0], self.group[0])
            self.assertNotIn('512:whole', gaps)

    def test_skip_comparison_when_unnecessary(self):
        for group in [[], self.group[:1], [self.group[0]]*2]:
            selected, distances = select(group, None, .19)
            self.assertEqual(len(selected), min(len(group), 1))
            self.assertEqual(distances, {})

    def test_single_image_early_stop_and_immutable_fits(self):
        calls = []

        def render(image, params):
            calls.append(image)
            params.fill(100.)
            return np.stack((image-1, image+1)), self.shutter

        result = first_pair(self.raw, lambda x: self.fits, render)
        self.assertEqual(len(calls), 1)
        self.assertIs(calls[0], self.raw)
        self.assertEqual([item.head for item in result], [1, 0])
        self.assertEqual([item.route for item in result], ["joint", "joint"])
        np.testing.assert_array_equal(self.fits, 1.)
        np.testing.assert_array_equal(self.raw, 124)

    def test_unchanged_input_is_not_a_restoration(self):
        def render(image, params):
            return np.stack((image, image)), self.shutter
        self.assertEqual(first_pair(self.raw, lambda x: self.fits, render), [])

    def test_unusable_calibration_and_predictions(self):
        for bad in (self.fits[:1], self.fits*np.nan, -self.fits):
            with self.assertRaises(ValueError):
                first_pair(self.raw, lambda x: bad, None)
        with self.assertRaises(ValueError):
            first_pair(self.raw, lambda x: self.fits, lambda x, p: (x, self.shutter))
        with self.assertRaises(ValueError):
            select(self.group, None, np.nan)
