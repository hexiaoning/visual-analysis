import unittest

import numpy as np

from portrait_discrete_exposure_1073 import camera, solve


class DiscreteExposure(unittest.TestCase):
    def test_constant_and_adjoint(self):
        rng = np.random.default_rng(1073)
        a = camera(rng.normal(size=(7, 21, 15, 2)).astype('f'))
        x, y = rng.normal(size=(2, 315))
        np.testing.assert_allclose(a@np.ones(315), 1, atol=1.e-6)
        self.assertAlmostEqual(x@(a@y), (a.T@x)@y, places=7)

    def test_inverse(self):
        motion = np.zeros((7, 25, 40, 2), 'f')
        motion[..., 0] = np.arange(-3, 4)[:, None, None]
        op = camera(motion)
        x = np.zeros((25, 40), 'f')
        x[:, 18:] = 180
        y = (op@x.ravel()).reshape(x.shape)
        z = solve(y, op, .012)
        self.assertLess(np.linalg.norm(z-x), np.linalg.norm(y-x))

    def test_invalid(self):
        with self.assertRaises(ValueError):
            camera(np.full((7, 4, 4, 2), np.nan))
        with self.assertRaises(ValueError):
            solve(None, None, -1)