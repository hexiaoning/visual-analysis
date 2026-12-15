import unittest

import cv2
import numpy as np

import portrait_motion_detail as motion


class MotionDetailTests(unittest.TestCase):
    def setUp(self):
        self.identity = np.eye(2, 3)
        self.raw = np.random.default_rng(7).integers(0, 256, (512, 512, 3), np.uint8)

    def test_single_frame_and_identity_residual(self):
        blobs = []

        def infer(blob):
            blobs.append(blob)
            return blob

        result, info = motion.estimate(self.raw, self.identity, infer)
        self.assertEqual(len(blobs), 1)
        self.assertEqual(blobs[0].shape, (1, 3, 256, 256))
        expected, diagnostics = motion.refine(self.raw, self.raw)
        np.testing.assert_array_equal(result, expected)
        self.assertEqual(info, diagnostics)
        self.assertFalse(info["accepted"])
        np.testing.assert_array_equal(result, self.raw)

    def test_replicated_crop_and_pixel_centers(self):
        m = np.array([[2., 0, 240.], [0, 2., 246.]])
        chip, transform = motion.context(self.raw, m)
        self.assertEqual(chip.shape, (256, 256, 3))
        np.testing.assert_allclose(transform @ [128, 128, 1], [256., 266.])
        np.testing.assert_array_equal(chip[128, 128], self.raw[10, 8])

    def test_signed_residual_and_padding(self):
        canvas = np.full((256, 256, 3), 128, np.uint8)
        raw = np.full_like(self.raw, 100)
        prediction = np.full((1, 3, 256, 256), 128/255, np.float32)
        prediction[:, 0] += .1
        prediction[:, 2] -= .1
        out = motion.merge(raw, canvas, self.identity, prediction)
        np.testing.assert_array_equal(out[0], raw[0])
        np.testing.assert_array_equal(out[256:], raw[256:])
        b, g, r = out[128, 128]
        self.assertTrue(b < g == 100 < r)

    def test_missing_texture_and_blur(self):
        uniform = np.full_like(self.raw, 73)
        result, info = motion.refine(uniform, self.raw)
        self.assertEqual(info["gain"], 0.)
        np.testing.assert_array_equal(result, uniform)
        soft = cv2.GaussianBlur(self.raw, (0, 0), 5.)
        _, mild = motion.refine(soft, np.clip(2*soft.astype(float)-128, 0, 255).astype(np.uint8))
        _, boosted = motion.refine(soft, np.clip(3*soft.astype(float)-256, 0, 255).astype(np.uint8))
        self.assertGreater(mild["gain"], boosted["gain"])

    def test_no_extra_gain_if_low_band_barely_changes(self):
        a = np.tile(np.arange(512, dtype=float), (512, 1))
        wave = 100 + 40*np.sin(a/12.)
        raw = np.repeat(wave.astype(np.uint8)[..., None], 3, axis=2)
        scene = np.repeat((wave + np.sin(a*2.)).astype(np.uint8)[..., None], 3, axis=2)
        result, info = motion.refine(raw, scene)
        self.assertTrue(info["accepted"])
        self.assertEqual(info["gain"], 0.)
        np.testing.assert_array_equal(result, scene)

    def test_invalid_geometry_and_nonfinite_prediction(self):
        for matrix in (np.zeros((2, 3)), np.eye(3), self.identity + 1e7):
            with self.assertRaises(ValueError):
                motion.context(self.raw, matrix)
        with self.assertRaises(ValueError):
            motion.estimate(self.raw, self.identity, lambda t: np.full_like(t, np.nan))
        with self.assertRaises(ValueError):
            motion.refine(self.raw, self.raw[:, :, 0])
