import unittest
import cv2
import numpy as np

from portrait_edge_learning_1216 import accumulate, clean_view, predict, solve


class EdgeTests(unittest.TestCase):
    def setUp(self):
        self.flat = np.full((512, 512, 3), 135, 'u1')

    def test_invalid(self):
        with self.assertRaises(ValueError):
            clean_view(self.flat, np.full((2, 3), np.nan))
        with self.assertRaises(ValueError):
            predict(self.flat, self.flat, np.full(51, np.inf))
        with self.assertRaises(ValueError):
            solve(np.eye(4), np.ones(4))

    def test_singular(self):
        weights = solve(np.zeros((51, 51)), np.zeros(51))
        result = predict(self.flat, self.flat, weights)
        for z in result:
            np.testing.assert_array_equal(z, self.flat)

    def test_learn_and_transfer(self):
        rng = np.random.default_rng(95)
        def synth():
            pic = self.flat.copy()
            for _ in range(85):
                x, y = rng.integers(128, 384, 2)
                col = int(rng.integers(30, 231))
                cv2.circle(pic, (x, y), int(rng.integers(4, 19)), (col,)*3, -1)
            return pic, cv2.GaussianBlur(pic, (0, 0), 2.5)
        ref, obs = synth()
        weights = solve(*accumulate(obs, ref, rng))
        other, view = synth()
        result = predict(view, view, weights)
        self.assertTrue(np.isfinite(weights).all())
        self.assertGreater(cv2.PSNR(result[0], other), cv2.PSNR(view, other))

    def test_constant_and_guard(self):
        from portrait_edge_learning_1216 import coherent, splice, broad
        for pic in (coherent(self.flat, self.flat), splice(self.flat, self.flat),
                    broad(self.flat, self.flat, 7.)):
            np.testing.assert_array_equal(pic, self.flat)
        with self.assertRaises(ValueError):
            broad(self.flat, self.flat, np.nan)

    def test_contrast_reversal(self):
        from portrait_edge_learning_1216 import coherent
        y = self.flat.copy()
        y[:, :256] = 40
        np.testing.assert_array_equal(coherent(y, 255-y), y)