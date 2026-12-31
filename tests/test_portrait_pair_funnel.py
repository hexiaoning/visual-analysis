import unittest
import numpy as np
from portrait_pair_funnel import funnel, combine_scales


class FunnelTest(unittest.TestCase):
    def setUp(self):
        self.g = np.full((9, 4, 2), .65)
        self.g[:, 0, 0] = self.g[:, 1, 1] = .9
        self.s = self.g.copy()
        self.c = np.ones((3, 2, 4))
        self.e = self.c.copy()

    def run_case(self):
        return funnel(self.g, self.s, self.c, self.e, 0, 1)

    def test_strict_preference(self):
        self.assertEqual(self.run_case()['accepted'], [[0, 1]])
        self.g[1, 1, 0] = .9
        r = self.run_case()
        self.assertTrue(r['center'])
        self.assertFalse(r['gradient'])
        self.assertTrue(r['embedding'])
        self.assertFalse(r['accepted'])

    def test_same_candidate(self):
        self.e[:, 1] = 0
        r = self.run_case()
        self.assertEqual(r['count'], 2)
        self.assertFalse(r['separate'])
        self.assertFalse(r['center'])

    def test_missed_detail(self):
        self.c[0, :, 0] = -.5
        self.assertEqual(self.run_case()['count'], 1)
        self.e[:] = 0
        self.assertEqual(self.run_case()['count'], 0)

    def test_wrong_shape(self):
        self.g = self.g[:8]
        with self.assertRaises(ValueError):
            self.run_case()

    def test_head_permutation(self):
        rng = np.random.default_rng(898)
        x = rng.integers(10, 245, (5, 512, 512, 3), dtype=np.uint8)
        orig = combine_scales(np.concatenate([x, x, x]))
        mixed = np.concatenate((x, x[[0, 3, 4, 1, 2]], x[[0, 2, 1, 3, 4]]))
        np.testing.assert_array_equal(orig, combine_scales(mixed))

    def test_constant(self):
        x = np.full((15, 512, 512, 3), 125, np.uint8)
        np.testing.assert_array_equal(combine_scales(x), x[:5])
        with self.assertRaises(ValueError):
            combine_scales(x[:5])
