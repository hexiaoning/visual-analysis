import unittest
import cv2
import numpy as np
from portrait_local_transfer import design, masks, moments, fit, render


class LocalTransferTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(874)
        self.gray = rng.normal(120, 7, size=(192, 192)).astype('f')
        self.refs = np.stack([np.roll(self.gray, x, 1) for x in [-2, -1, 1, 2]])

    def test_symmetric_order_and_ties(self):
        for frames in [self.refs, np.repeat(self.refs[:1], 4, axis=0)]:
            g, c = moments(self.gray, frames)
            h, d = moments(self.gray, frames[::-1])
            np.testing.assert_allclose(g, h)
            np.testing.assert_allclose(c, d)
            self.assertTrue(np.isfinite(fit(g, c)).all())

    def test_kernel_matches_training_features(self):
        weights = fit(*moments(self.gray, self.refs))
        for w in weights[:, :, 2]:
            kernel = w.reshape(9, 9).copy()
            kernel[4, 4] -= kernel.sum()
            actual = cv2.filter2D(self.gray, -1, kernel, borderType=cv2.BORDER_REFLECT101)
            target = design(self.gray).reshape(-1, 81) @ w
            np.testing.assert_allclose(actual.ravel(), target, atol=1.e-4)

    def test_no_flat_field_change(self):
        p = np.full((512, 512, 3), 130, np.uint8)
        w = fit(*moments(self.gray, self.refs))
        for mode in range(7):
            np.testing.assert_array_equal(render(p, p, w, mode), p)
        self.assertLessEqual(masks().sum(0).max(), 1.000001)
        with self.assertRaises(ValueError):
            render(p, p, w, 7)
        with self.assertRaises(ValueError):
            fit(*moments(self.gray, self.refs), penalty=0)

    def test_quantized_region_constraints(self):
        from portrait_local_transfer import constrained_detail
        from portrait_branches import measured_features
        rng = np.random.default_rng(874)
        a = rng.integers(0, 256, (512, 512, 3), dtype='uint8')
        b = np.roll(a, 5, axis=1)
        c = constrained_detail(a, b)
        f = measured_features([a, c], np.ones((512, 512), 'f'))
        for x, y in zip(np.split(f[0], np.cumsum([128, 128, 120])*176),
                        np.split(f[1], np.cumsum([128, 128, 120])*176)):
            self.assertGreaterEqual(4*(x @ y), .965-1.e-5)
        self.assertFalse(np.array_equal(a, c))
        flat = np.full_like(a, 128)
        np.testing.assert_array_equal(flat, constrained_detail(flat, b))
        with self.assertRaises(ValueError):
            constrained_detail(a, b, 1.)
