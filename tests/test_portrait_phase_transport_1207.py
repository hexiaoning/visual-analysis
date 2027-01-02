import unittest
import numpy as np
from portrait_phase_transport_1207 import camera_for, fields, fit, transport


class PhaseTransportTest(unittest.TestCase):
    def test_equivariant(self):
        img = np.random.default_rng(12).integers(0, 255, (512, 512, 3), dtype=np.uint8)
        z = fields(img)
        w = fields(img.transpose(1, 0, 2).copy())
        np.testing.assert_allclose(z, w.transpose(1, 0, 2, 3)[:, :, ::-1], atol=2.e-4)

    def test_fit(self):
        x = np.random.default_rng(16).normal(size=(200, 2, 40))
        y = x[..., 4] - x[..., 9]
        coeff = fit(x, y)
        np.testing.assert_allclose(x @ coeff, y, atol=.003)
        with self.assertRaises(ValueError):
            fit(x, y[:, 0])

    def test_replay(self):
        cam = camera_for(np.zeros((64, 64, 3), np.uint8))
        img = np.random.default_rng(2).integers(10, 230, (512, 512, 3), dtype=np.uint8)
        obs = cam.forward(img)
        original, variant = transport(obs, img, np.ones(40, 'f'), (0., 1.))
        np.testing.assert_array_equal(original, img)
        self.assertFalse(np.array_equal(original, variant))
        np.testing.assert_array_equal(cam.forward(variant), obs)
        with self.assertRaises(ValueError):
            list(transport(obs, img, np.ones(40, 'f')*np.nan))