import unittest
import cv2
import numpy as np

import portrait_conditioned_displacement as fit


class DisplacementTest(unittest.TestCase):
    def setUp(self):
        self.draft = np.full((512, 512, 3), 130, np.uint8)
        cv2.ellipse(self.draft, (220, 240), (50, 20), 0, 0, 360, (24, 37, 38), -1)
        self.camera = fit.BlockMeanCamera(16)
        self.raw = self.camera.forward(np.roll(self.draft, 4, axis=1))

    def test_posterior_against_dense_system(self):
        rng = np.random.default_rng(16)
        size = 5
        residual = rng.normal(size=(size, size))
        gradient = rng.normal(size=(2, size, size))
        mean, draw = fit._condition(residual, gradient, 2)
        blocks = []
        jac = []
        for j, radius in enumerate((1.42, 1.42, 2.6)):
            kernel = fit._kernel(size, radius)
            blocks.append(np.kron(kernel, kernel))
            jac.append(np.diag((gradient[j]*3.6).ravel()) if j < 2 else np.eye(size**2)*6)
        cov = sum(h@k@h.T for h, k in zip(jac, blocks))
        b = np.linalg.solve(cov+16*np.eye(size**2), residual.ravel())
        for j in range(3):
            np.testing.assert_allclose(mean[j].ravel(), blocks[j]@jac[j].T@b, atol=2.e-5)
        self.assertGreater(np.std(draw), 0.)
        np.testing.assert_array_equal(fit._condition(residual, gradient, 2)[1], draw)

    def test_direction_exact_replay_and_draws(self):
        before = self.camera.forward(self.draft).astype(float)-self.raw
        views = list(fit.refine(self.raw, self.draft, 51))
        self.assertEqual(len(views), 3)
        self.assertLess(views[0][2], np.sqrt(np.mean(before**2)))
        for _, pic, _ in views:
            np.testing.assert_array_equal(self.camera.forward(pic), self.raw)
        self.assertFalse(np.array_equal(views[1][1], views[2][1]))

    def test_bounded_slope(self):
        flow = np.random.default_rng(3).normal(size=(32, 32, 2)).astype('f')*30
        x, y = fit._maps(flow)
        for dx, dy in [(0, 1), (1, 0)]:
            h = np.diff(x, axis=dx)-dx
            v = np.diff(y, axis=dx)-dy
            self.assertLess(float(np.max(np.hypot(h, v))), .721)

    def test_identity_and_validation(self):
        p = np.full_like(self.draft, 80)
        q = list(fit.fields(self.camera.forward(p), p))
        self.assertEqual(len(q), 1)
        np.testing.assert_array_equal(fit.transport(p, q[0]), p)
        with self.assertRaises(ValueError):
            list(fit.fields(self.raw, self.draft, -2))
        with self.assertRaises(ValueError):
            list(fit.fields(self.raw.astype('f'), self.draft))
        with self.assertRaises(ValueError):
            fit.transport(p, np.full((32, 32, 2), np.nan, np.float32))

    def test_screen_gate(self):
        old = dict(low=.86, mean=.87, correlation=.94, error=4., detail=3.)
        ok = dict(low=.87, mean=.89, correlation=.95, error=3.6, detail=3.)
        self.assertTrue(fit.improves(old, ok))
        for key, bad in dict(low=.84, mean=.86, correlation=.92, error=4.3, detail=2.5).items():
            self.assertFalse(fit.improves(old, dict(ok, **{key: bad})))
