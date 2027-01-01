import unittest
import cv2
import numpy as np

from portrait_exposure_covariance import endpoints, endpoint_field


class CovarianceTest(unittest.TestCase):
    def test_flat(self):
        x = np.full((512, 512, 3), 111, np.uint8)
        np.testing.assert_array_equal(endpoint_field(x, x), 0.)

    def test_reverse(self):
        rng = np.random.default_rng(923)
        y = rng.integers(0, 256, (512, 512, 3), dtype=np.uint8)
        x = cv2.GaussianBlur(y, (0, 0), 2.)
        f = endpoint_field(x, y)
        self.assertGreater(np.linalg.norm(f), 0)
        pair = endpoints(y, f, 2.)
        np.testing.assert_array_equal(pair[0].astype(int)+pair[1], 2*y.astype(int))
        np.testing.assert_array_equal(pair[::-1], endpoints(y, -f, 2.))
        np.testing.assert_array_equal(endpoints(y, f, 0)[0], y)

    def test_invalid(self):
        x = np.zeros((512, 512, 3), np.uint8)
        with self.assertRaises(ValueError):
            endpoint_field(x, x[:, :-1])
        with self.assertRaises(ValueError):
            endpoints(x, np.full((512, 512, 2), np.nan), 1.)
