import unittest
import numpy as np
from portrait_sensor_order import tiled_delta, transport


class SensorOrderTest(unittest.TestCase):
    def test_tiling(self):
        x = np.random.default_rng(3).normal(size=(783, 907)).astype('f')
        delta = tiled_delta(x, lambda z: np.stack([z*2]*5))
        np.testing.assert_array_equal(delta, np.stack([x]*5))

    def test_transport(self):
        x = np.full((720, 720, 3), 80, np.uint8)
        for pose in (np.eye(2, 3), np.array([[1., 0., -85.], [0., 1., 138.]])):
            d, valid = transport(x, pose, lambda z: np.stack([z+9]*5))
            np.testing.assert_array_equal(d[:, valid], 9.)
            np.testing.assert_array_equal(d[:, ~valid], 0.)
            self.assertEqual(valid.sum(), 512*(512-pose[1, 2]))

    def test_invalid(self):
        with self.assertRaises(ValueError):
            transport(np.ones((512, 512, 3), np.uint8), np.zeros((2, 3)), None)
        with self.assertRaises(ValueError):
            tiled_delta(np.ones((4, 4), 'f'), lambda z: z)
