import unittest

import numpy as np

from portrait_contour_match import contours, counts, summarize


def edges(xs, direction=1):
    return np.array([(0, x) for x in xs]), np.array([(0, direction) for _ in xs])


class ContourTest(unittest.TestCase):
    def test_duplicate_cannot_reuse_edge(self):
        row = counts(edges([1]), edges([0, 2]))
        self.assertEqual(row, (1, 1, 2))
        self.assertEqual(summarize([row])["precision"], .5)
        self.assertEqual(summarize([row])["recall"], 1.)

    def test_maximum_not_greedy(self):
        self.assertEqual(counts(edges([3, 0]), edges([1, 6])), (2, 2, 2))

    def test_polarity_and_radius(self):
        self.assertEqual(counts(edges([1]), edges([1], -1))[0], 0)
        self.assertEqual(counts(edges([1]), edges([5]))[0], 0)
        self.assertEqual(counts(edges([1]), edges([4]))[0], 1)

    def test_empty_and_missing(self):
        self.assertIsNone(summarize([counts(edges([]), edges([]))])["f1"])
        self.assertEqual(summarize([counts(edges([0]), edges([]))])["f1"], 0.)

    def test_bgr_image(self):
        pic = np.zeros((512, 512, 3), dtype=np.uint8)
        pic[231:] = 255
        parts = contours(pic)
        self.assertEqual(summarize([counts(p, p) for p in parts])["f1"], 1.)
        with self.assertRaises(ValueError):
            contours(pic[1:])