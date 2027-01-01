import unittest
from unittest.mock import patch

import numpy as np

from portrait_neighbors_977 import calibrate, candidates, conservative, describe


class TestNeighbors(unittest.TestCase):
    def setUp(self):
        self.row = dict(guarded=False, fit=[1, .96, .9, .9, .9, .9],
                        edge=[1, 2, 2, 2, 2, 2], rms=6)
        self.geo = dict(source_to_face=[[1, 0, 2], [0, 1, 3]],
                        score=.85, observed_fraction=.9)
        self.x = np.stack([describe(self.row, self.geo)]*3)
        self.h = np.zeros((3, 6, 4), bool)
        self.h[:, 3] = True
        self.model = calibrate(self.x, self.h)

    def choose(self):
        return conservative(self.row, self.geo, self.model, lambda a, b: False)

    def test_order_and_veto(self):
        self.assertEqual(self.choose(), [3])
        self.row['fit'][3] = .4
        self.assertEqual(self.choose(), [1])

    def test_boundary(self):
        self.row['fit'][1] = .95
        self.assertEqual(self.choose(), [3])
        self.row['fit'][1] = .949
        self.assertEqual(self.choose(), [1])

    def test_guard(self):
        self.assertEqual(conservative({'guarded': True}, None, None, None), [1])

    def test_tie_and_invalid(self):
        self.h[:] = False
        self.model = calibrate(self.x, self.h)
        self.assertEqual(self.choose(), [1])
        with self.assertRaises(ValueError):
            calibrate(self.x, self.h[:, 1:])
        self.geo['score'] = np.nan
        with self.assertRaises(ValueError):
            self.choose()

    def test_inference_uses_existing_views(self):
        pics = np.zeros((6, 4, 4, 3), np.uint8)
        with patch('portrait_polyphase_976.candidates', return_value=(pics, self.row)), \
             patch('portrait_retain_anchor.distinct_views', return_value=lambda a, b: False):
            output, row = candidates(pics[0], self.geo, None, self.model)
        self.assertIs(output, pics)
        self.assertEqual(row['ids'], [3])