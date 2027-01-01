import unittest
import numpy as np

from portrait_native_residual_1041 import describe, fit, predict, targets_for_training


class ResidualTest(unittest.TestCase):
    def setUp(self):
        self.img = np.random.default_rng(1).integers(0, 256, (512, 512, 3), dtype=np.uint8)
        self.field = np.zeros((4, 32, 32, 2), 'f')
        self.d = np.zeros((32, 32, 66), 'f')

    def test_exposure_order(self):
        self.field[:, :, :, 0] = np.array([-3, -1, 1, 3])[:, None, None]
        a = targets_for_training(self.field)
        np.testing.assert_allclose(a, targets_for_training(self.field[::-1]), atol=1e-5)
        self.assertTrue((a[:, :, 2] > 2).all())
        self.assertTrue((a[:, :, [0, 1, 3, 4, 5]] == 0).all())

    def test_stationary(self):
        d = describe(self.img, self.img)
        self.assertEqual(d.shape, self.d.shape)
        model = fit([(d, self.field), (self.d, self.field)])
        out = predict(self.img, d, model)
        np.testing.assert_array_equal(out, np.stack([self.img]*6))

    def test_uniform_displacement(self):
        self.field[..., 1] = 2
        model = fit([(self.d, self.field)]*2)
        out = predict(self.img, self.d, model)
        np.testing.assert_array_equal(out[1, 140:360, 105:380], self.img[142:362, 105:380])
        np.testing.assert_array_equal(out[0], self.img)
        np.testing.assert_array_equal(out[5], out[1])

    def test_invalid(self):
        with self.assertRaises(ValueError):
            fit([(self.d, self.field)])
        with self.assertRaises(ValueError):
            describe(self.img[:, :20], self.img)
        self.field[0, 0, 0, 1] = np.nan
        with self.assertRaises(ValueError):
            targets_for_training(self.field)