import unittest

import numpy as np

from portrait_spectral_motion import aligned_path, axis_code, rotate_code, spectrum


class SpectralMotionTest(unittest.TestCase):
    def test_sinusoid(self):
        row = 128 + 100*np.cos(np.arange(448)*np.pi/4)
        src = np.tile(row, (448, 1)).astype('uint8')
        features = spectrum(src)
        self.assertEqual(features.shape, (81, 12, 24))
        self.assertEqual(features.mean((0, 1)).argmax(), 0)
        self.assertEqual(spectrum(src.T).mean((0, 1)).argmax(), 12)

    def test_order(self):
        v = np.array([[3., 4.], [0., 0.]])
        np.testing.assert_allclose(axis_code(v), axis_code(-v))
        np.testing.assert_allclose(rotate_code(axis_code(v), 12),
                                   axis_code(v[:, ::-1]*[-1, 1]), atol=1.e-6)

    def test_path(self):
        g = np.zeros((9, 9, 3), 'f')
        g[..., 0] = g[..., 2] = 100.
        guide = np.ones((512, 512, 2), 'f')
        a = [[0, -1, 448], [1, 0, 0]]
        flow = aligned_path(g, a, guide)
        self.assertEqual(flow.shape, (4, 512, 512, 2))
        np.testing.assert_allclose(flow[0, 200, 200], [0, 32], atol=1.e-4)
        np.testing.assert_allclose(flow[::-1], -flow)
        np.testing.assert_allclose(aligned_path(g, a, -guide), -flow)
        self.assertFalse(aligned_path(g, a, guide*0).any())
        with self.assertRaises(ValueError):
            aligned_path(g, np.zeros((2, 3)), guide)
