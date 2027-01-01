import unittest

import cv2
import numpy as np

from portrait_echo_1008 import fit, unique_sources


class ExposureTests(unittest.TestCase):
    def test_no_signal(self):
        flat = np.zeros((512, 512, 3), np.uint8)
        result = fit(flat, flat)
        self.assertEqual(result['eye'], 0.)
        self.assertEqual(result['weights'], [])
        with self.assertRaises(ValueError):
            fit(flat[1:], flat)

    def test_double(self):
        rng = np.random.default_rng(1008)
        x = cv2.resize(rng.integers(0, 256, (50, 50, 3), dtype=np.uint8), (512, 512))
        y = cv2.addWeighted(np.roll(x, 24, axis=0), .5, np.roll(x, -24, axis=0), .5, 0.)
        r = fit(y, x)
        self.assertEqual(set(r['path'][:2]), {(0, 24), (0, -24)})
        self.assertGreater(r['eye'], .97)
        self.assertLess(r['direct'], .5)
        y[196:266] = 0
        other = fit(y, x)
        self.assertEqual(other['path'], r['path'])
        np.testing.assert_allclose(other['weights'], r['weights'], atol=1e-5)
        self.assertLess(other['eye'], .5)

    def test_warps(self):
        self.assertEqual(unique_sources([3, 5, 4, 2]), [3, 4])
        self.assertEqual(unique_sources([4, 2]), [4])
        self.assertEqual(unique_sources([1]), [1])
        with self.assertRaises(ValueError):
            unique_sources([2, 1])