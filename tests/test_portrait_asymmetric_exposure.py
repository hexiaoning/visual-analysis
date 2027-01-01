import unittest
import numpy as np

from portrait_asymmetric_exposure import asymmetric_views


class ExposureTest(unittest.TestCase):
    def test_direction_reverses_endpoints(self):
        x = np.random.default_rng(31).integers(0, 256, (512, 512, 3), dtype=np.uint8)
        a, b, c = asymmetric_views(x, (8, -3))
        d, e, f = asymmetric_views(x, (-8, 3))
        for u, v in [(a, d), (b, f), (c, e)]:
            np.testing.assert_array_equal(u, v)
        self.assertGreater(np.std(b.astype(float)-c), 1.)
        for y in asymmetric_views(x, (0, 0)):
            np.testing.assert_array_equal(x, y)

    def test_constant_and_invalid_path(self):
        x = np.full((512, 512, 3), 123, np.uint8)
        for y in asymmetric_views(x, (0, 20)):
            np.testing.assert_array_equal(x, y)
        for path in [(np.nan, 0.), (1.,), (38., 40.)]:
            with self.assertRaises(ValueError):
                list(asymmetric_views(x, path))
