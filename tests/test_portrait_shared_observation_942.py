import unittest

import numpy as np

from portrait_shared_observation_942 import (condition, distances, minimum_budget, observe,
                                             pairs, project, refine)


class SharedObservation(unittest.TestCase):
    def test_round_trip(self):
        rng = np.random.default_rng(942)
        for side, levels in ((4, 3), (8, 2), (16, 6), (32, 256)):
            target = rng.integers(0, levels, (side, side), dtype=np.uint8)
            x = rng.integers(0, 256, size=(512, 512), dtype=np.uint8)
            p = project(target, levels, x)
            np.testing.assert_array_equal(observe(p, side, levels), target)
            np.testing.assert_array_equal(project(target, levels, p), p)

    def test_near_boundary(self):
        x = np.full((512, 512), 128, np.uint8)
        y = project(np.ones((4, 4), np.uint8), 4, x)
        np.testing.assert_array_equal(y, 127)

    def test_low_distance_and_pairing(self):
        o = np.ones((4, 4), np.uint8)
        means = np.broadcast_to(np.arange(120, 132)[:, None, None], (12, 4, 4))
        cost = distances(o, 4, means)
        self.assertEqual(cost[0], 0.)
        self.assertGreater(cost[-1], 0.)
        ids = pairs(o, 4, means, np.eye(12), 6)
        self.assertEqual(len(set(np.ravel(ids))), 12)

    def test_lower_bound(self):
        self.assertEqual(minimum_budget(np.eye(40), .55), 14)
        self.assertEqual(minimum_budget(np.ones((40, 1)), .55), 1)
        with self.assertRaises(ValueError):
            minimum_budget(np.ones((4, 2)), .8)
        rng = np.random.default_rng(942)
        for _ in range(100):
            x = rng.normal(size=(10, 5))
            x /= np.linalg.norm(x, axis=1, keepdims=True)
            y = rng.normal(size=(25, 5))
            y /= np.linalg.norm(y, axis=1, keepdims=True)
            covered = x[np.max(x@y.T, 1) >= .7]
            if len(covered):
                cap = (covered@y.T >= .7).sum(0).max()
                self.assertLessEqual(minimum_budget(covered, .7), np.ceil(len(covered)/cap))

    def test_bad_input(self):
        with self.assertRaises(ValueError):
            project(np.full((8, 8), 2, np.uint8), 2, np.zeros((512, 512), np.uint8))

    def test_condition_replays(self):
        rng = np.random.default_rng(140)
        source = rng.integers(0, 256, (512, 512), dtype=np.uint8)
        for n, l in ((16, 32), (32, 256)):
            o = rng.integers(0, l, (n, n), dtype=np.uint8)
            p = condition(o, l, source)
            np.testing.assert_array_equal(observe(p, n, l), o)

    def test_refinement_preserves_the_code(self):
        rng = np.random.default_rng(1)
        anchor = rng.integers(0, 256, (512, 512), dtype=np.uint8)
        o = observe(anchor, 32, 256)
        inputs = rng.integers(0, 256, (4, 512, 512), dtype=np.uint8)
        views = refine(o, 256, anchor, inputs)
        for v in views:
            np.testing.assert_array_equal(observe(v, 32, 256), o)
