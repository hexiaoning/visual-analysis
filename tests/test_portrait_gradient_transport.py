import unittest

import cv2
import numpy as np

import portrait_gradient_transport as g


class LiftTests(unittest.TestCase):
    def test_cell_offsets_cancel(self):
        rng = np.random.default_rng(712)
        x = rng.integers(-80, 81, (48, 64)).astype('f')
        shift = rng.integers(-50, 51, (3, 4)).repeat(16, 0).repeat(16, 1)
        np.testing.assert_array_equal(g.gradient_lift(x), g.gradient_lift(x+shift))

    def test_laplacian(self):
        y, x = np.indices((48, 64), dtype='f')
        field = x+2*y
        out = g.gradient_lift(field)
        def laplace(z):
            q = np.pad(z, 1, mode='edge')
            return 4*z-q[1:-1, :-2]-q[1:-1, 2:]-q[:-2, 1:-1]-q[2:, 1:-1]
        np.testing.assert_allclose(laplace(out)+out/49, laplace(field), atol=.0002)

    def test_uniform(self):
        x = np.full((16, 16), 24., 'f')
        self.assertFalse(g.gradient_lift(x).any())
        np.testing.assert_array_equal(g._balance(x, x), x)

    def test_checks(self):
        for field in (np.zeros((12, 21)), np.zeros((32, 32, 3)), np.full((32, 16), np.nan)):
            with self.assertRaises(ValueError):
                g.gradient_lift(field)

    def test_replay(self):
        rng = np.random.default_rng(12)
        raw = rng.integers(50, 196, (32, 32, 3), dtype='u1')
        anchor = cv2.resize(raw, (512, 512), interpolation=cv2.INTER_NEAREST)
        prior = g.PatchPrior(rng.integers(54, 173, (32, 384, 320), dtype='u1'))
        pics = list(g.variants(raw, [anchor]*5, prior, .32))
        self.assertEqual(len(pics), 8)
        self.assertFalse(np.array_equal(pics[-1], pics[-2]))
        for p in pics:
            self.assertTrue(g.texture.CAMERA.contains(raw, p))
            np.testing.assert_array_equal(p[:128], anchor[:128])
