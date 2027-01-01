import unittest

import numpy as np

from portrait_coherent_edge_1044 import exposure, generate, split


class ExposureTests(unittest.TestCase):
    def setUp(self):
        self.x = np.full((512, 512, 3), 120, np.uint8)

    def test_identity(self):
        np.testing.assert_array_equal(generate(self.x, self.x), np.stack([self.x]*6))

    def test_known_two_lobes(self):
        rng = np.random.default_rng(1044)
        p = rng.integers(0, 256, self.x.shape, dtype=np.uint8)
        x = np.rint(.5*np.roll(p, -7, axis=1) + .5*np.roll(p, 7, axis=1)).astype(np.uint8)
        k = exposure(x, p)
        self.assertGreaterEqual(k.min(), 0)
        self.assertAlmostEqual(float(k.sum()), 1., places=5)
        a, b = split(k)
        np.testing.assert_allclose(a+b, k, atol=1e-6)
        self.assertEqual(sorted([np.unravel_index(t.argmax(), t.shape) for t in (a, b)]),
                         [(32, 25), (32, 39)])

    def test_reject_invalid(self):
        with self.assertRaises(ValueError):
            exposure(self.x, self.x[::2])
        with self.assertRaises(ValueError):
            split(np.zeros((65, 65)))
        with self.assertRaises(ValueError):
            split(np.full((65, 65), np.nan))

    def test_capture_paths_and_lighting(self):
        from portrait_coherent_edge_1044 import neutral_candidates, relight
        pair = neutral_candidates(self.x, lambda x: x)
        np.testing.assert_array_equal(pair[0], pair[1])
        result = relight(self.x, np.stack([self.x+40, self.x]))
        np.testing.assert_array_equal(result[0], self.x+8)
        np.testing.assert_array_equal(result[1], self.x)

    def test_blend_keeps_fine_structure(self):
        from portrait_coherent_edge_1044 import blend
        p = self.x.copy()
        p[:, ::2] += 20
        p[:, 1::2] -= 20
        result = blend(p, [self.x])
        np.testing.assert_array_equal(result[0], p)