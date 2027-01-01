import unittest

import numpy as np

from portrait_motion_modes import trajectory, endpoints, motion_modes


class MotionTest(unittest.TestCase):
    def test_temporal_sign_is_irrelevant(self):
        data = np.random.default_rng(987).normal(size=(20, 6, 6, 2))
        original = data.copy()
        fields = motion_modes(data)
        np.testing.assert_array_equal(data, original)
        data[::2] *= -1
        np.testing.assert_allclose(fields, motion_modes(data), atol=1.e-6)
        self.assertEqual(fields.shape, (4, 8, 8, 2))

    def test_exact_mean_and_reversal(self):
        rng = np.random.default_rng(43)
        x = rng.integers(0, 256, (512, 512, 3), dtype=np.uint8)
        x[:20] = 0
        x[20:40] = 255
        v = motion_modes(rng.normal(size=(8, 6, 6, 2)))[0]
        a, b = endpoints(x, v)
        self.assertFalse(np.array_equal(a, b))
        np.testing.assert_array_equal(a.astype(int)+b, 2*x.astype(int))
        np.testing.assert_array_equal([a, b], endpoints(x, -v)[::-1])

    def test_bad_inputs(self):
        for x in (np.zeros((4, 6, 6, 2)), np.zeros((5, 5, 5, 2)),
                  np.full((5, 6, 6, 2), np.nan)):
            with self.assertRaises(ValueError):
                motion_modes(x)

    def test_four_exposure_exactness(self):
        rng = np.random.default_rng(44)
        x = rng.choice(np.array([0, 1, 7, 120, 254, 255], np.uint8), (512, 512, 3))
        v = rng.uniform(-14, 14, (8, 8, 2)).astype('f')
        frames = trajectory(x, v)
        self.assertEqual(frames.dtype, np.uint8)
        np.testing.assert_array_equal(frames.sum(0), 4*x.astype(int))
        self.assertFalse(np.array_equal(frames[0], frames[-1]))
        self.assertFalse(np.array_equal(frames[0].astype(int)+frames[-1], 2*x.astype(int)))
