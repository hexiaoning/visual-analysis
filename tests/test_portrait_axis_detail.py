import unittest

import numpy as np

from portrait_axis_detail import estimate, field, samples


class AxisDetailTest(unittest.TestCase):
    def test_wrap(self):
        grid = np.zeros((9, 9, 3), 'f')
        grid[..., 0] = -10
        grid[..., 2] = 10
        grid[::2, :, 1] = .01
        grid[1::2, :, 1] = -.01
        f = field(grid)
        self.assertTrue(np.all(f[..., 1] > 9.99))
        with self.assertRaises(ValueError):
            field(grid[:8])

    def test_flat(self):
        y, x = np.indices((5, 6))
        gray = np.full((448, 448), 50, 'uint8')
        a, rms = samples(gray, np.zeros((448, 448, 2), 'f'), y, x)
        np.testing.assert_allclose(a, 0, atol=1.e-5)
        np.testing.assert_allclose(rms, 5.)

    def test_weighted_exposure(self):
        rng = np.random.default_rng(855)
        weights = [rng.normal(size=shape).astype('f')*.1 for shape in
                   [(25, 6), 6, (6, 5), 5, (5, 4), 4]]
        img = rng.integers(0, 256, (448, 448), dtype='uint8')
        grid = np.ones((9, 9, 3), 'f')*10.
        a, b, c, d = estimate(img, grid, weights)
        np.testing.assert_allclose(a+2*b+2*c+d, 0., atol=3.e-5)
        self.assertGreater(np.std(a-d), 0.)
