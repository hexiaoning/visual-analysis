import unittest

import numpy as np

from portrait_schedule_987 import signature, neighbors, prioritize
from portrait_split_987 import split


class TestSchedule(unittest.TestCase):
    def test_complement(self):
        hits = np.array([[[1, 1, 0, 0], [1, 1, 0, 0], [0, 0, 1, 0]]], bool)
        self.assertEqual(prioritize(hits, [1], 3), [0, 2, 1])
        self.assertEqual(prioritize(hits, [1], 1), [0])

    def test_protect_and_weight(self):
        hits = np.zeros((2, 3, 4), bool)
        hits[0, 1] = hits[1, 2] = True
        self.assertEqual(prioritize(hits, [1, 4], 1), [2])
        self.assertEqual(prioritize(hits, [1, 4], 2, anchor=True), [0, 2])
        for bad in ([1, -1], [0, 0], [np.nan, 1]):
            with self.assertRaises(ValueError):
                prioritize(hits, bad, 2)

    def test_signals(self):
        q = signature(np.zeros((512, 512, 3), np.uint8))
        w = neighbors(q, np.stack([q, q+2]))
        self.assertEqual(w[0], 1.)
        self.assertGreater(w[0], w[1])
        with self.assertRaises(ValueError):
            signature(np.zeros((512, 512), np.uint8))


class TestExposure(unittest.TestCase):
    def test_exact_mean_and_time_reversal(self):
        x = np.random.default_rng(123).integers(0, 256, (512, 512, 3), dtype=np.uint8)
        a, b, _, _ = split(x, 3.25, -2.5)
        np.testing.assert_array_equal(a.astype(int)+b, 2*x.astype(int))
        c, d, _, _ = split(x, -3.25, 2.5)
        self.assertLessEqual(abs(c.astype(int)-b).max(), 1)
        self.assertLessEqual(abs(d.astype(int)-a).max(), 1)

    def test_static_and_input_validation(self):
        x = np.full((512, 512, 3), 112, np.uint8)
        for img in split(x, 0., 0.):
            np.testing.assert_array_equal(img, x)
        with self.assertRaises(ValueError):
            split(x, 4., np.inf)


class TestPosition(unittest.TestCase):
    def test_oracle_interval_contains_exhaustive_result(self):
        from itertools import product
        from portrait_position_987 import bounds
        rng = np.random.default_rng(987)
        for _ in range(10):
            maps = np.zeros((4, 9, 625))
            maps[:, :, :3] = rng.uniform(.3, .95, (4, 9, 3))
            optimum = max(np.mean([maps[j, :, k] for j, k in enumerate(ids)], axis=0).min()
                          for ids in product(range(3), repeat=4))
            _, common, lower, upper = bounds(maps)
            self.assertLessEqual(common, lower)
            self.assertLessEqual(lower, optimum+1.e-8)
            self.assertLessEqual(optimum, upper+1.e-8)

    def test_independent_positions(self):
        from portrait_position_987 import bounds
        maps = np.zeros((4, 9, 625))
        for j in range(4):
            maps[j, :, j] = 1.
        np.testing.assert_allclose(bounds(maps), [0., .25, 1., 1.])