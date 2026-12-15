import unittest

import numpy as np

from portrait_set_selection import representatives, select


class SelectionTests(unittest.TestCase):
    def setUp(self):
        self.free = np.zeros((3, 3), bool)
        self.dist = np.array([[0., .1, 2.], [.1, 0., 2.], [2., 2., 0.]])

    def test_can_replace_a_duplicate_without_losing_a_remote_face(self):
        blocked = self.free.copy()
        blocked[0, 1] = blocked[1, 0] = True
        self.assertEqual(representatives(self.dist, blocked, [.5, .1, .2], 2), (1, 2))
        with self.assertRaises(ValueError):
            representatives(self.dist, blocked, [.5, .1, .2], 3)

    def test_rejects_closest_pair_if_conflicting(self):
        blocked = ~self.free
        np.fill_diagonal(blocked, False)
        blocked[0, 2] = blocked[2, 0] = False
        self.assertEqual(representatives(self.dist, blocked, [.5, 0., .1], 2), (0, 2))

    def test_tail_and_permutation(self):
        p = np.array([0., .1, .2, 2., 4.])
        dist = np.abs(p[:, None] - p[None, :])
        order = np.array([4, 1, 0, 3, 2])
        for ids in (np.arange(5), order):
            index, = representatives(dist[ids][:, ids], np.zeros_like(dist), np.zeros(5), 1)
            self.assertEqual(ids[index], 3)

    def test_invalid_costs_and_budget(self):
        for cost in ([1, 2], [-1, 0, 0], [np.nan, 0, 0], [0]*13):
            with self.assertRaises(ValueError):
                representatives(self.dist, self.free, cost, 1)
        for n in (0, 4, 1.5):
            with self.assertRaises(ValueError):
                representatives(self.dist, self.free, [1]*3, n)
        with self.assertRaises(ValueError):
            representatives(np.triu(self.dist), self.free, [1]*3, 1)

    def test_replay_filter_precedes_comparison(self):
        image = np.zeros((512, 512, 3), np.uint8)
        seen = []
        chosen = select([image]*3, [1., 2., .3], lambda i, j: seen.append((i, j)), 1)
        self.assertEqual(seen, [(0, 2)])
        self.assertEqual(chosen, [2])
        self.assertEqual(select([image]*2, [0., 0.], lambda *_: False, 1), [0])
        with self.assertRaises(ValueError):
            select([image[:128]], [1.], None, 1)
