import unittest

import numpy as np

from portrait_rotational_exposure_1105 import fit, generate, motion, shutter


class RotationalExposure(unittest.TestCase):
    def test_projection_fit(self):
        rng = np.random.default_rng(51)
        x, y = rng.uniform(-110, 110, (2, 180))
        angles = rng.uniform(-np.pi, np.pi, len(x))
        nx, ny = np.cos(angles), np.sin(angles)
        field = motion(x, y, np.array([6., 3., 12., -15., 7., -1.]))
        mag = abs(nx*field[:, 0]+ny*field[:, 1])
        params = fit(np.column_stack((x, y, nx, ny, mag)))
        est = motion(x, y, params[0])
        self.assertLess(min(np.mean(abs(field-s*est)) for s in (1, -1)), .3)

    def test_no_evidence(self):
        x = np.full((512, 512, 3), 120, 'uint8')
        out, diag = generate(x, np.ones((512, 512)))
        self.assertEqual(diag['edges'], 0)
        self.assertTrue(np.all(out == 120))

    def test_invalid(self):
        with self.assertRaises(ValueError):
            fit(np.full((8, 5), np.nan))
        with self.assertRaises(ValueError):
            shutter(np.zeros((5, 6, 3)))
        with self.assertRaises(ValueError):
            generate(np.zeros((512, 512, 3), 'uint8'), np.full((512, 512), np.nan))

    def test_adjoint(self):
        rng = np.random.default_rng(1105)
        v = rng.normal(0, 5, (32, 31, 2)).astype('f')
        a = shutter(v)
        self.assertTrue(np.allclose(a@np.ones(992), 1.))
        x, y = rng.normal(size=(2, 992))
        self.assertAlmostEqual(float((a@x)@y), float(x@(a.T@y)), places=9)
        np.testing.assert_allclose(a@x, shutter(-v)@x, atol=1.e-6)

    def test_original_support(self):
        a = np.random.default_rng(43).integers(0, 256, (512, 512, 3), 'uint8')
        mask = np.ones((512, 512), 'f')
        mask[:225] = 0
        z, _ = generate(a, mask)
        self.assertEqual(z.shape, (8, 512, 512, 3))
        self.assertTrue(np.all(z[:, :225] == a[:225]))

    def test_narrow_profiles(self):
        rng = np.random.default_rng(305)
        samples = rng.uniform(-1, 1, (40, 5))
        samples[:, :2] *= 110
        samples[:, 4] = 6.
        self.assertTrue(np.any(fit(samples)))
        np.testing.assert_array_equal(fit(samples, conservative=True), 0.)

    def test_translation_only(self):
        a = np.random.default_rng(8).integers(0, 256, (512, 512, 3), 'uint8')
        z, _ = generate(a, np.ones((512, 512)), rotation=False)
        for start in (0, 4):
            self.assertTrue(np.all(z[start:start+4] == z[start]))