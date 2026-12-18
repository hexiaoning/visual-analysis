import unittest
import numpy as np
import portrait_screen_rolloff as method


class ScreenRolloffTest(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(733)
        self.a = rng.integers(0, 256, (512, 512, 3), dtype=np.uint8)
        self.b = np.flip(self.a, axis=1).copy()

    def test_identity_and_boundary(self):
        for q in method.bands(self.a, self.a):
            self.assertTrue(np.array_equal(q, self.a))
        n, w = method.bands(self.a, self.b)
        q, weights = method.fit(self.a, n, w, self.a)
        self.assertEqual(len(weights), 4)
        self.assertTrue(all(0. <= v <= 1. for v in weights.values()))
        self.assertTrue(np.array_equal(q[:100], self.a[:100]))

    def test_invalid(self):
        with self.assertRaises(ValueError):
            list(method.bands(self.a, self.b[::2]))
        with self.assertRaises(ValueError):
            method.fit(self.a, self.a, self.b, self.a, steps=0)
