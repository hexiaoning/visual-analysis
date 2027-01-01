import unittest

import cv2
import numpy as np

from portrait_equal_exposure import expose
from portrait_ghost_958 import choose, distinct_pair, split


class SeparationTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(958)
        self.x = rng.integers(0, 256, (512, 512, 3), dtype=np.uint8)
        self.f = np.full((512, 512, 2), 10.5, 'f')

    def test_exact_replay_and_sign(self):
        a, b = split(self.x, self.f)
        np.testing.assert_array_equal(expose(a, b), self.x)
        np.testing.assert_array_equal(split(self.x, -self.f), [b, a])
        self.assertFalse(np.array_equal(a, b))

    def test_blank(self):
        self.assertEqual(choose(self.x*0), ())

    def test_invalid(self):
        self.f[0, 0] = np.inf
        with self.assertRaises(ValueError):
            split(self.x, self.f)

    def test_no_duplicates(self):
        self.assertFalse(distinct_pair(self.x, self.x, self.x))

    def test_filter_only(self):
        x = (self.x//4+96).astype('f')
        step = np.rint(x-cv2.GaussianBlur(x, (0, 0), 3.))
        self.assertFalse(distinct_pair(x.astype('uint8'), (x+step).astype('uint8'),
                                       (x-step).astype('uint8')))