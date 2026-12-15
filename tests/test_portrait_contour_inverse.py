"""Single-photo recovery. All test images and measurements are procedural."""

import unittest

import cv2
import numpy as np

from scripts import portrait_contour_inverse as inverse
from scripts import portrait_contour_optics as optics


class ContourTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(54)
        self.raw = self.rng.integers(32, 220, (96, 96, 3), dtype=np.uint8)

    def test_reflection_adjoint_including_corners(self):
        x, y = self.rng.normal(size=(2, 25, 32, 3))
        for size in (1, 3, 7, 17):
            k = self.rng.random((size, size))
            k /= k.sum()
            a = (inverse.convolve(x, k) * y).sum()
            b = (x * inverse.adjoint(y, k)).sum()
            self.assertAlmostEqual(a, b, places=8)

    def test_local_prior_is_symmetric_positive(self):
        x, y, guide = self.rng.normal(size=(3, 16, 17, 3)).astype("f") * 30
        weights = [inverse.weight(guide, axis, 0.002, 0.018, 4.0) for axis in (0, 1)]
        p, q = [inverse.regularizer(t, weights) for t in (x, y)]
        self.assertGreater(float((p * x).sum()), 0)
        self.assertTrue(np.isclose((p * y).sum(), (q * x).sum(), atol=0.001))

    def test_reject_bad_inputs_and_negative_shutters(self):
        for k in [
            np.ones((2, 2)) * 0.25,
            np.eye(3),
            np.array([[np.nan]]),
            np.array([[2.0, -1.0, 0.0]] * 3) / 3,
        ]:
            with self.assertRaises(ValueError):
                inverse.recover(self.raw, k)
        for bad in (self.raw[:48], self.raw.astype("f"), self.raw[:, :, 0]):
            with self.assertRaises(ValueError):
                optics.predict(bad)

    def test_flat_crop_has_no_hypothesis(self):
        self.assertIsNone(optics.predict(np.full_like(self.raw, 191)))

    def test_disk_and_motion_are_positive_unit_mass(self):
        for law in [
            dict(family="motion", angle=45.0, length=6.2, sigma=0.48),
            dict(family="disk", radius=2.65),
        ]:
            k = optics.kernel(law)
            taps = inverse.shutter(k)
            self.assertEqual(taps.shape, (19, 19))
            self.assertEqual(int(taps.sum()), 2**20)
            self.assertGreaterEqual(taps.min(), 0)
            self.assertTrue(np.allclose(k, k[::-1, ::-1]))

    def test_replay_on_encoded_pixels(self):
        # The estimator only sees the rounded blurred observation.
        x = cv2.GaussianBlur(self.raw, (5, 5), 0.75)
        k = optics.kernel(dict(family="disk", radius=1.83))
        raw = inverse.convolve(x, k)
        frozen = raw.copy()
        result = optics.predict(raw)
        self.assertIsNotNone(result)
        self.assertTrue(np.array_equal(raw, frozen))
        self.assertGreaterEqual(result.detail_gain, 1.10)
        self.assertIsNone(result.sigma)
        ok, encoded = cv2.imencode(".png", result.pixels)
        self.assertTrue(ok)
        y = cv2.imdecode(encoded, 1)
        model = optics.kernel(optics.estimate(raw))
        taps = inverse.shutter(model).astype("d") / 2**20
        diff = (cv2.filter2D(y.astype("d"), -1, taps) - raw) / 255.0
        self.assertLessEqual(np.max(np.abs(diff)), 0.018)
        self.assertLessEqual(np.sqrt(np.mean(diff**2)), 0.0055)

    def test_fallback_preserves_monochrome(self):
        g = cv2.GaussianBlur(self.raw[..., :1], (7, 7), 0.84)
        x = np.repeat(g[..., None], 3, axis=2)
        candidate = inverse.reconstruct(x, None)
        self.assertIsNotNone(candidate)
        self.assertIn(candidate.sigma, (0.69, 0.60, 0.53, 0.47))
        self.assertLessEqual(candidate.detail_gain, 1.8)
        self.assertTrue((candidate.pixels == candidate.pixels[..., :1]).all())


if __name__ == "__main__":
    unittest.main()
