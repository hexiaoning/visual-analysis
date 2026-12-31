import unittest

import numpy as np

from portrait_quantile_grid import basis, generate, loss, patches, synthesize, targets


class QuantileGridTest(unittest.TestCase):
    def test_orthogonal(self):
        a = basis()
        np.testing.assert_allclose(a@a.T, np.eye(20), atol=1.e-6)
        np.testing.assert_allclose(a.sum(1), 0., atol=1.e-6)

    def test_gradient(self):
        rng = np.random.default_rng(98)
        target = rng.normal(size=(10, 20))
        x = rng.normal(size=(10, 60))
        direction = rng.normal(size=x.shape)
        h = 1.e-6
        fd = (loss(x+h*direction, target)[0]-loss(x-h*direction, target)[0])/(2*h)
        self.assertAlmostEqual(float(fd), float((loss(x, target)[1]*direction).sum()), places=6)

    def test_constant(self):
        x, y = targets(np.full((192, 192), 120., 'f'))
        np.testing.assert_array_equal(x, 0)
        np.testing.assert_allclose(synthesize(y), 0., atol=.0001)

    def test_exact_quantization(self):
        rng = np.random.default_rng(23)
        obs = rng.integers(0, 256, (32, 32, 3), 'uint8')
        weights = [rng.normal(0., .1, s).astype('f')
                   for s in [(49, 5), (5,), (5, 4), (4,), (4, 60), (60,)]]
        count = 0
        for img in generate(obs, weights):
            total = img.reshape(32, 16, 32, 16, 3).sum((1, 3))
            np.testing.assert_array_equal((total+128)//256, obs)
            count += 1
        self.assertEqual(count, 7)

    def test_invalid(self):
        with self.assertRaises(ValueError):
            patches(np.full((32, 32), np.nan, 'f'))
        with self.assertRaises(ValueError):
            synthesize(np.zeros((10, 20)))
        with self.assertRaises(ValueError):
            loss(np.zeros((10, 3)), np.zeros((10, 20)))

    def test_shared_observation(self):
        from portrait_quantile_grid import transfer_fine
        obs = np.full((32, 32, 3), 96, 'uint8')
        outline = np.full((512, 512, 3), 96, 'uint8')
        texture = outline.copy()
        texture[::2] += 12
        texture[1::2] -= 12
        result = transfer_fine(obs, outline, texture)
        self.assertGreater(result.std(), 10.)
        total = result.reshape(32, 16, 32, 16, 3).sum((1, 3))
        np.testing.assert_array_equal((total+128)//256, obs)
        with self.assertRaises(ValueError):
            transfer_fine(obs, outline, texture+2)