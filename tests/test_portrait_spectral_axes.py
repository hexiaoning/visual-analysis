import unittest
import cv2
import numpy as np
from portrait_spectral_axes import blur_axis, generate


class LocalAxesTest(unittest.TestCase):
    def test_constant(self):
        a = np.full((512, 512, 3), 110, np.uint8)
        pics, axes = generate(a)
        self.assertEqual(pics.shape, (18, 512, 512, 3))
        self.assertTrue((pics == 110).all())
        np.testing.assert_allclose(axes, 0, atol=1e-9)

    def test_horizontal_motion(self):
        noise = np.random.default_rng(123).normal(128, 30, (128, 128))
        patch = cv2.blur(noise, (9, 1))
        for x in (patch, patch.T):
            axis = blur_axis(x)
            along, across = axis if x is patch else axis[::-1]
            self.assertGreater(abs(along), 2*abs(across))
            self.assertLessEqual(np.linalg.norm(axis), 9.00001)

    def test_locality_and_order(self):
        image = np.random.default_rng(1).integers(0, 256, (512, 512, 3), dtype='uint8')
        pics, axes = generate(image)
        np.testing.assert_array_equal(pics[0], image)
        np.testing.assert_array_equal(pics[2:, :32], np.repeat(pics[1:2, :32], 16, 0))
        self.assertFalse(np.array_equal(pics[2], pics[17]))
        self.assertTrue(np.isfinite(axes).all())

    def test_strength(self):
        image = np.random.default_rng(3).integers(0, 256, (512, 512, 3), dtype='uint8')
        low, axis = generate(image)
        full, large = generate(image, strength=1, sharpen=True)
        np.testing.assert_array_equal(low[1], image)
        np.testing.assert_allclose(axis*4, large)
        self.assertFalse(np.array_equal(full[1], image))
        with self.assertRaises(ValueError):
            generate(image, strength=-1)

    def test_invalid(self):
        with self.assertRaises(ValueError):
            generate(np.zeros((512, 512), np.uint8))
        with self.assertRaises(ValueError):
            blur_axis(np.full((128, 128), np.nan))
