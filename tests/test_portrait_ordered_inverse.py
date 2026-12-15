import unittest

import cv2
import numpy as np

from portrait_ordered_inverse import OrderedInverse, predict, features


class OrderedInverseTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(370)
        self.kernel = np.array([[0., 1., 0.], [2., 6., 2.], [0., 1., 0.]])
        self.first = rng.integers(0, 256, (23, 29, 3), dtype=np.uint8)
        self.second = cv2.GaussianBlur(self.first, (3, 3), .75)
        self.blur = cv2.filter2D((self.first * .5 + self.second * .5), -1,
                                 self.kernel / self.kernel.sum())

    def test_flat_colour_and_kernel_scale(self):
        image = np.full_like(self.first, [73, 128, 255])
        center, values = features(image, self.kernel)
        np.testing.assert_allclose(center, image, atol=1.e-5)
        np.testing.assert_allclose(values, 0, atol=1.e-5)
        a = features(self.blur, self.kernel)
        b = features(self.blur, self.kernel * 10.)
        for x, y in zip(a, b):
            np.testing.assert_allclose(x, y, atol=1.e-5)

    def test_supervision_order_is_preserved(self):
        def fit(left, right):
            model = OrderedInverse()
            model.observe(self.blur, self.kernel, left, right)
            return predict(self.blur, self.kernel, model.solve())

        result = fit(self.first, self.second)
        reversed_result = fit(self.second, self.first)
        self.assertEqual(result.shape, (2, *self.first.shape))
        self.assertGreaterEqual(result.min(), 0)
        self.assertLessEqual(result.max(), 255)
        np.testing.assert_allclose(result, reversed_result[::-1], atol=1.e-5)
        for i, ref in enumerate((self.first, self.second)):
            self.assertLess(np.mean((result[i] - ref)**2), np.mean((result[1-i] - ref)**2))

    def test_streaming_additivity_and_repeated_targets(self):
        model = OrderedInverse()
        model.observe(self.blur, self.kernel, self.first, self.first, stride=3, phase=2)
        copy = model.solve()
        model.observe(self.blur, self.kernel, self.first, self.first, stride=3, phase=2)
        np.testing.assert_allclose(copy, model.solve(), atol=1.e-6)
        self.assertLess(np.max(np.abs(copy[:, 0] - copy[:, 1])), 1.e-6)

    def test_bad_inputs(self):
        for bad in (np.zeros((3, 3)), np.ones((2, 3)), -self.kernel,
                    np.full((1, 1), np.nan)):
            with self.assertRaises(ValueError):
                features(self.blur, bad)
        model = OrderedInverse()
        with self.assertRaises(ValueError):
            model.solve()
        with self.assertRaises(ValueError):
            model.observe(self.blur, self.kernel, self.first, self.second, phase=1)
        with self.assertRaises(ValueError):
            model.observe(self.blur, self.kernel, self.first, self.second[:-1])
        with self.assertRaises(ValueError):
            predict(self.blur, self.kernel, np.ones((7, 2)))
