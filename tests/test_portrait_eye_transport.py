import itertools
import unittest
import numpy as np
from portrait_eye_transport import match_luminance


class BrightnessTest(unittest.TestCase):
    def test_replay_and_color(self):
        rng = np.random.default_rng(843)
        a = rng.integers(0, 256, (512, 512, 3), dtype=np.uint8)
        b = a.copy()
        b[220:260, 160:340] = np.roll(b[220:260, 160:340], 8, axis=1)
        out = match_luminance(a, b)
        self.assertEqual(out.dtype, a.dtype)
        self.assertTrue(np.any(out != a))
        diff = out.astype(int) - a
        self.assertFalse(np.ptp(diff, axis=2).any())
        self.assertFalse(diff.reshape(32, 16, 32, 16, 3).sum((1, 3)).any())
        np.testing.assert_array_equal(out[:208], a[:208])
        np.testing.assert_array_equal(match_luminance(a, a), a)

    def test_integer_optimum_with_saturated_neighbors(self):
        # All but three pixels have zero room for a common RGB offset.
        a = np.empty((512, 512, 3), dtype=np.uint8)
        a[:] = [0, 255, 100]
        a[0, :3] = [2, 100, 253]
        b = a.copy()
        b[0, :3, 1] = [99, 105, 101]
        out = match_luminance(a, b)
        delta = out[0, :3, 1].astype(int)-100
        target = np.array([-1, 5, 1])*.587
        def loss(d):
            return np.sum((target-d)**2)
        minimum = min(loss(d) for d in itertools.product(range(-2, 3), repeat=3)
                      if sum(d) == 0)
        self.assertAlmostEqual(loss(delta), minimum)

    def test_dimensions(self):
        with self.assertRaises(ValueError):
            match_luminance(np.zeros((1, 3)), np.zeros((1, 3)))