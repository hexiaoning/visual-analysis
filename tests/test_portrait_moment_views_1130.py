import unittest
import numpy as np
from portrait_moment_views_1130 import render, retain
from portrait_strip_camera_1119 import observe


class ViewTests(unittest.TestCase):
    def test_projection(self):
        rng = np.random.default_rng(1130)
        center = rng.integers(0, 256, (512, 512, 3), dtype='uint8')
        obs = observe(center)
        views = render(obs, center, rng.normal(128, 10, (7, 512, 512)).astype('f'))
        self.assertEqual(len(views), 6)
        for v in views:
            np.testing.assert_array_equal(observe(v), obs)

    def test_retention(self):
        links = [(0, 1), (0, 2), (1, 2), (0, 3), (1, 4), (0, 4)]
        quality = [1.]*8
        quality[4] = .2
        self.assertEqual(retain(2, [1.]*8, quality, .5, links), [0, 1, 2])
        with self.assertRaises(ValueError):
            retain(2, [1.]*8, quality, .5, links[1:])
        self.assertEqual(retain(0, [None]*6, [1.]*6, .5, []), [])