import unittest

import numpy as np

from portrait_edge_displacement import fit, render, targets


class EdgeDisplacementTest(unittest.TestCase):
    def test_swapping_time(self):
        y, x = np.indices((80, 80), dtype='f')
        raw = 100+x+0.1*y
        planes = np.stack([raw, raw+4, raw-2, raw+2, raw-4])
        t = targets(planes)
        np.testing.assert_allclose(t[..., 0], 0., atol=.0001)
        np.testing.assert_allclose(t[..., 1], -4., atol=.0001)
        np.testing.assert_allclose(t[..., 2], 4., atol=.0001)
        np.testing.assert_allclose(targets(planes[[0, 4, 3, 2, 1]]), t, atol=.0001)

    def test_stationary_training(self):
        x = np.random.default_rng(8).integers(0, 256, (64, 64), dtype=np.uint8)
        weights = fit([np.repeat(x[None], 5, axis=0)])
        maps = render(x.astype('f'), weights)
        np.testing.assert_array_equal(maps, np.repeat(x[None], 5, axis=0))
        with self.assertRaises(ValueError):
            render(x.astype('f'), weights[:-1])
