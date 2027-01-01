import unittest

import numpy as np

from portrait_cover_949 import plan, render, shortlist
from portrait_shared_observation_942 import observe


class TestCover(unittest.TestCase):
    def test_clusters_and_self_exclusion(self):
        x = np.kron(np.eye(3), np.ones((4, 4)))
        a = plan(x, x, np.zeros(12), 3, 3)
        self.assertEqual(set(a[:, 0]//4), {0, 1, 2})
        for row in a:
            self.assertEqual(len(set(row)), 4)
            self.assertTrue(np.all(row//4 == row[0]//4))
        np.fill_diagonal(x, -1.)
        np.testing.assert_array_equal(a, plan(x, x, np.zeros(12), 3, 3))

    def test_marginal_gain(self):
        rng = np.random.default_rng(88)
        x, y = rng.uniform(0, 1, (2, 10, 10))
        d = rng.uniform(0, 20, 10)
        p = 1./(1.+(d/18.)**2)
        z = p[:, None]/(1.+np.exp((.55-x)/.08))/(1.+np.exp((.40-y)/.09))
        np.fill_diagonal(z, 0.)
        best = np.zeros(10)
        for k in plan(x, y, d, 5, 2)[:, 0]:
            gains = np.maximum(z-best, 0.)@p
            self.assertAlmostEqual(gains.max(), gains[k])
            best = np.maximum(best, z[k])

    def test_render(self):
        rng = np.random.default_rng(17)
        bank = rng.integers(0, 256, (4, 512, 512), np.uint8)
        code = observe(bank[0], 4, 3)
        pics = render(code, 3, bank, np.arange(4))
        np.testing.assert_array_equal(pics[0], bank[0])
        for q in pics:
            np.testing.assert_array_equal(observe(q, 4, 3), code)
        with self.assertRaises(ValueError):
            render(code, 3, bank, np.array([0, 0]))

    def test_invalid(self):
        x = np.eye(4)
        for d in (np.full(4, -1.), np.full(4, np.nan)):
            with self.assertRaises(ValueError):
                plan(x, x, d, 2, 1)

    def test_exclude_all_sources(self):
        g = np.zeros((3, 7))
        g[0, :2] = 1.
        g[1, 5] = .8
        g[2, 6] = .65
        groups = np.array([[0, 1], [0, 2], [0, 3]])
        self.assertEqual(shortlist(g, g, groups, np.zeros(7), 3), [1, 2, 0])
        with self.assertRaises(ValueError):
            shortlist(g, g, groups-1, np.zeros(7), 3)
