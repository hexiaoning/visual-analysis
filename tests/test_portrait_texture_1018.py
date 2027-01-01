import unittest

import numpy as np

from portrait_texture_1018 import compile_model, render, texture


class Texture(unittest.TestCase):
    def setUp(self):
        self.image = np.random.default_rng(8).integers(0, 256, (512, 512, 3), dtype=np.uint8)
        self.d = np.zeros((512, 512, 2), 'f')

    @staticmethod
    def fake(inputs):
        x, f = inputs
        d = np.repeat(np.repeat(f[:, :1], 2, axis=2), 2, axis=3)
        return [np.concatenate((x-d, x+d))]

    def test_order(self):
        self.d[:, :, 0] = 2
        a, b = render(self.image, self.image, self.d, self.fake)
        c, d = render(self.image, self.image, -self.d, self.fake)
        np.testing.assert_array_equal(a, d)
        np.testing.assert_array_equal(b, c)
        self.assertFalse(np.array_equal(a, b))
        self.assertEqual(a.dtype, np.uint8)

    def test_static(self):
        a, b = render(self.image, self.image, self.d, self.fake)
        np.testing.assert_array_equal(a, b)
        np.testing.assert_array_equal(a[:30], self.image[:30])

    def test_shapes(self):
        with self.assertRaises(ValueError):
            texture(self.image, self.d, self.fake)
        self.d[0, 0] = np.nan
        with self.assertRaises(ValueError):
            render(self.image, self.image, self.d, self.fake)
        with self.assertRaises(ValueError):
            compile_model({}, size=31)

    def test_border_and_regional_loss(self):
        import cv2
        from portrait_texture_1018 import passes_texture
        self.d[:, :, 0] = 9
        a, b = render(self.image, self.image, self.d, self.fake)
        np.testing.assert_array_equal(a[:, -1], self.image[:, -1])
        np.testing.assert_array_equal(b[:, 0], self.image[:, 0])
        self.assertTrue(passes_texture(self.image, self.image))
        blurred = self.image.copy()
        blurred[170:290, 110:260] = cv2.GaussianBlur(blurred[170:290, 110:260], (0, 0), 8.)
        self.assertFalse(passes_texture(self.image, blurred))

    def test_replacement(self):
        from portrait_texture_1018 import assemble
        center = self.image.copy()
        for score, use in ((.8, True), (.2, False)):
            pics, info = assemble(self.image, self.image, center, [], lambda _: score)
            self.assertEqual(info['corrected'], use)
            self.assertEqual(info['ids'], [0])
            self.assertIs(pics[0], center if use else self.image)

    def test_screen_bypass(self):
        from unittest.mock import patch
        from portrait_texture_1018 import generate
        with patch('portrait_camera_979.screen_route', return_value=(self.image, 1., True)):
            pics, info = generate(self.image, self.image, None, None, None)
        self.assertEqual(info['ids'], [0])
        self.assertFalse(info['corrected'])
        self.assertIs(pics[0], self.image)