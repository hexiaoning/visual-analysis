import unittest

import numpy as np

from portrait_phase_transfer_980 import gradient, integrate, transfer


class TestGradientTransfer(unittest.TestCase):
    def test_neumann_eigenmode(self):
        x = np.tile(np.cos((np.arange(32)+.5)*np.pi/32), (24, 1)).astype('f')
        eigen = 4*np.sin(np.pi/64)**2
        np.testing.assert_allclose(integrate(gradient(x)), x*eigen/(eigen+.04),
                                   atol=1.e-5)

    def test_random_normal_equations(self):
        f = np.random.default_rng(980).normal(size=(24, 32, 2)).astype('f')
        z = integrate(f)
        residual = gradient(z)-f
        for v in (z, np.ones_like(z), f[:, :, 0]):
            self.assertAlmostEqual(float((gradient(v)*residual).mean()*2+
                                         .04*(z*v).mean()), 0., places=5)

    def test_veto_reversed_and_unsupported_edges(self):
        x = np.full((512, 512, 3), 40, 'uint8')
        x[:, 250:] = 160
        np.testing.assert_array_equal(transfer(x, x, 255-x), x)
        np.testing.assert_array_equal(transfer(x*0, x*0, x), x*0)
        np.testing.assert_array_equal(transfer(x, x, x), x)

    def test_transfer_and_clipping(self):
        x = np.full((512, 512, 3), 10, 'uint8')
        x[:, 250:] = 95
        y = transfer(x, x, x*2)
        self.assertGreater(y[255, 250, 0], 95)
        self.assertLess(y[255, 249, 0], 10)
        self.assertEqual(y.dtype, np.uint8)

    def test_invalid(self):
        with self.assertRaises(ValueError):
            integrate(np.zeros((16, 16, 2)), 0)
        with self.assertRaises(ValueError):
            integrate(np.full((16, 16, 2), np.inf))

    def test_contrast_identity_and_finite_flat(self):
        from portrait_phase_transfer_980 import match_contrast
        flat = np.full((512, 512, 3), 96, 'uint8')
        stripes = flat.copy()
        stripes[::2] = 144
        np.testing.assert_array_equal(match_contrast(stripes, stripes), stripes)
        np.testing.assert_array_equal(match_contrast(stripes, flat), flat)
        self.assertLess(match_contrast(flat, stripes).std(), stripes.std())