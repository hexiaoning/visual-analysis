import unittest

import numpy as np

from portrait_select_970 import features, fit, select


class RankTests(unittest.TestCase):
    def setUp(self):
        self.row = dict(fit=[1.]*6, edge=[1.]*6, rms=.2)

    def test_replace_anchor(self):
        h = np.zeros((3, 6, 4), bool)
        h[:, 3] = True
        b = fit([self.row]*3, h)
        self.assertEqual(select(self.row, b, lambda i, j: False), [3])
        self.assertEqual(select(self.row, b, lambda i, j: i == 5), [3, 5])

    def test_quality_filter_before_rank(self):
        b = np.zeros(30)
        b[1:3] = 1.
        self.row['fit'][2] = .54
        self.row['edge'][3] = 2.1
        self.assertEqual(select(self.row, b, lambda i, j: False), [1])

    def test_no_source(self):
        self.assertEqual(select(self.row, np.zeros(30), lambda i, j: True), [1, 2, 3, 4, 5])

    def test_validation(self):
        with self.assertRaises(ValueError):
            fit([self.row], np.zeros((1, 6, 4)))
        with self.assertRaises(ValueError):
            select(self.row, np.zeros(29), None)
        self.row['edge'][0] = np.nan
        with self.assertRaises(ValueError):
            features(self.row)