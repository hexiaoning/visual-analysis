import unittest

import numpy as np

from portrait_shape_947 import dictionary, generate, deform
from portrait_shared_observation_942 import observe


class TestShape(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(947)
        self.db = dictionary(rng.integers(0, 256, (20, 256, 256), np.uint8))
        self.anchor = rng.integers(0, 256, (512, 512), np.uint8)
        self.obs = observe(self.anchor, 16, 32)
        self.guide = observe(self.anchor, 32, 256)

    def test_replay_and_diversity(self):
        pics, ids = generate(self.obs, self.guide, self.anchor, self.db, 3)
        self.assertEqual(pics.shape, (8, 512, 512))
        np.testing.assert_array_equal(pics[0], self.anchor)
        for q in pics:
            np.testing.assert_array_equal(observe(q, 16, 32), self.obs)
        warped = deform(pics, self.obs)
        self.assertEqual(warped.shape, (4, 512, 512))
        for q in warped:
            np.testing.assert_array_equal(observe(q, 16, 32), self.obs)
        for indices in ids.T:
            self.assertEqual(len(set(indices)), 3)
        self.assertGreater(np.mean(pics[3] != pics[5]), .05)

    def test_deterministic_ties(self):
        obs = np.zeros_like(self.obs)
        guide = np.zeros_like(self.guide)
        anchor = np.zeros_like(self.anchor)
        a, ids = generate(obs, guide, anchor, self.db, 2)
        b, other = generate(obs, guide, anchor, self.db, 2)
        np.testing.assert_array_equal(a, b)
        np.testing.assert_array_equal(ids, other)

    def test_invalid_data(self):
        with self.assertRaises(ValueError):
            dictionary(np.zeros((4, 256, 256), np.uint8))
        for count in (True, 0, 17):
            with self.assertRaises(ValueError):
                generate(self.obs, self.guide, self.anchor, self.db, count)
        with self.assertRaises(ValueError):
            generate(self.obs+32, self.guide, self.anchor, self.db)
