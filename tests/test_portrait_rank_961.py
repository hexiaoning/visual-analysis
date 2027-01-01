import unittest

import numpy as np

from portrait_rank_961 import SLOTS, choose, features, order, train


class RankTests(unittest.TestCase):
    def setUp(self):
        self.records = {j: dict(edge=[1.]*6, fit=[1.]*6, motion=[0.]*4, rms=1.,
                                peaks=[[20, 0, .05]]) for j, _ in SLOTS}

    def test_fit_preference(self):
        x = features(self.records)
        y = np.zeros((4, len(SLOTS), 4), bool)
        y[:, 5] = True
        w = train(np.stack([x]*4), y)
        primary, fixed = order(self.records, w)
        self.assertEqual(primary[0], 5)
        self.assertEqual(fixed[:2], [3, 5])
        self.assertNotIn(8, primary)

    def test_replay_metadata_ignored(self):
        before = features(self.records)
        self.records[955].update(ids=[1], hits=[True], i=90)
        np.testing.assert_array_equal(before, features(self.records))

    def test_group_validation(self):
        with self.assertRaises(ValueError):
            train(np.zeros((1, 16, 3)), np.ones((1, 16, 3), bool))

    def test_pairwise_and_limit(self):
        self.assertEqual(choose([3, 2, 1, 0, 5, 7],
                                lambda a, b: abs(a-b) > 1), [3, 1, 5])
        self.assertEqual(choose([3, 3, 4], lambda a, b: False), [3])

    def test_invalid_limit(self):
        with self.assertRaises(ValueError):
            choose([0], None, 0)