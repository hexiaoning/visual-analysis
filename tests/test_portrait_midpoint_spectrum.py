import unittest

import numpy as np

from portrait_midpoint_spectrum import _translation, local_pair_offset, midpoint_offset


class MidpointSpectrumTests(unittest.TestCase):
    def test_inverse_of_random_complex_band_pair(self):
        rng = np.random.default_rng(61)
        x = rng.normal(size=71) + 1j * rng.normal(size=71)
        h = .4 * (rng.normal(size=71) + 1j * rng.normal(size=71))
        first, second = x, (1 + 2 * h) * x
        middle = (first + second) / 2.
        change = midpoint_offset(h, 1.e-14) * middle
        np.testing.assert_allclose(middle - change, first, atol=1.e-10)
        np.testing.assert_allclose(middle + change, second, atol=1.e-10)

    def test_cancelled_band_is_finite(self):
        self.assertEqual(midpoint_offset(-1., .05), 0.)
        for ridge in (0., -1., np.inf, np.nan):
            with self.assertRaises(ValueError):
                midpoint_offset(.5, ridge)

    def test_negative_and_positive_fractional_shift(self):
        line = np.random.default_rng(7).normal(size=32)
        for step in (-2., -1.8, -.1, 0., 1.3):
            with self.subTest(step=step):
                phase = _translation(step, 2 * np.pi * np.fft.rfftfreq(line.size))
                actual = np.fft.irfft(np.fft.rfft(line) * phase)
                n = int(np.floor(step))
                expected = ((1 - step + n) * np.roll(line, -n)
                            + (step - n) * np.roll(line, -n - 1))
                np.testing.assert_allclose(actual, expected, atol=1.e-12)

    def test_no_edits_and_constant_images(self):
        rng = np.random.default_rng(18)
        psf = np.ones((3, 3)) / 9.
        for shape in ((1, 1), (11, 33), (32, 32), (97, 96)):
            image = rng.random((*shape, 3))
            flow = rng.normal(size=(*shape, 2))
            opts = dict(detail=.5, ridge=.3, tile=16)
            np.testing.assert_allclose(local_pair_offset(image, psf, flow, amount=0., **opts), 0.)
            image[:] = [.2, .5, .8]
            np.testing.assert_allclose(local_pair_offset(image, psf, flow, amount=1., **opts), 0., atol=1.e-10)

    def test_cross_camera_suppression_and_rgb8_midpoint(self):
        rng = np.random.default_rng(12)
        raw = rng.integers(45, 205, size=(37, 51, 3)).astype(np.int16)
        motion = np.ones((37, 51, 2)) * .5
        opts = dict(amount=1.85, detail=.45, ridge=.22, tile=16)
        same = local_pair_offset(raw / 255., [[1.]], motion, **opts)
        changes = local_pair_offset(raw / 255., np.ones((5, 5)) / 25., motion, **opts)
        self.assertGreater(np.linalg.norm(changes), 4 * np.linalg.norm(same))
        room = np.minimum(raw, 255 - raw)
        codes = np.rint(np.clip(255 * changes, -room, room)).astype(np.int16)
        left, right = (raw - codes).astype(np.uint8), (raw + codes).astype(np.uint8)
        np.testing.assert_array_equal(left.astype(np.int16) + right, 2 * raw)

    def test_reject_invalid_input(self):
        image = np.zeros((9, 8, 3))
        flow = np.zeros((9, 8, 2))
        opts = dict(amount=1., detail=.5, ridge=.1)
        for invalid in ([[0.]], [[2.]], [[.5, .5]], [[np.nan]], [[-.1, 1., .1]]):
            with self.assertRaises(ValueError):
                local_pair_offset(image, invalid, flow, **opts)
        with self.assertRaises(ValueError):
            local_pair_offset(image, [[1.]], flow[1:], **opts)
        with self.assertRaises(ValueError):
            local_pair_offset(image, [[1.]], flow, tile=15, **opts)
