import unittest

import numpy as np

from portrait_patch_motion import grid_patches, patches
from portrait_sensor_motion import native_correction, render_native


class SensorMotionTests(unittest.TestCase):
    def test_stripes_match_whole_rectangular_image(self):
        rng = np.random.default_rng(12)
        w = [rng.normal(size=s).astype('f')*.1 for s in
             [(174, 10), (10,), (10, 6), (6,), (6, 4), (4,)]]
        x = rng.normal(size=(73, 99)).astype('f')
        z = rng.normal(size=(4, 73, 99)).astype('f')
        full = native_correction(x, z, w, stripe=80)
        stripes = native_correction(x, z, w, stripe=16)
        np.testing.assert_allclose(full, stripes, atol=1.e-5)

    def test_grid_limits(self):
        x = np.zeros((20, 30), dtype='f')
        z = np.zeros((4, 20, 30), dtype='f')
        a, b = np.array([19]), np.array([29])
        self.assertEqual(grid_patches(x, z, a, b)[0].shape, (1, 174))
        with self.assertRaises(ValueError):
            patches(x, z, a, b)
        with self.assertRaises(ValueError):
            grid_patches(x, z, b, a)
        with self.assertRaises(ValueError):
            grid_patches(x, z, a, b+1)

    def test_temporal_render_and_limits(self):
        x = np.full((9, 11, 3), [6, 100, 250], np.uint8)
        v = np.broadcast_to(np.array([-12., -2., 2., 12.])[:, None, None], (4, 9, 11))
        out = render_native(x, v)
        np.testing.assert_array_equal(out[:, 0, 0, 0], [0, 4, 8, 11])
        self.assertFalse(np.ptp(out.astype(int)-x, axis=3).any())
        np.testing.assert_array_equal(render_native(x, v, 0.), np.stack([x]*4))

    def test_invalid(self):
        x = np.ones((11, 12, 3), np.uint8)
        with self.assertRaises(ValueError):
            render_native(x, np.full((4, 11, 12), np.nan))
        with self.assertRaises(ValueError):
            native_correction(x[..., 0], np.zeros((4, 11, 12)), [], 0)
