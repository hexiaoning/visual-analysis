import unittest

import cv2
import numpy as np

from portrait_glare_cover_1218 import (AREA, conditioned, dark_support, forward, generate,
                                       glare, recover_visible, render, residuals, train)


class TestGlare(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cv2.setNumThreads(1)
        rng = np.random.default_rng(1218)
        cls.bank = rng.integers(0, 256, (5, 136, 304, 3), dtype='u1')
        cls.base = np.full((512, 512, 3), 160, 'u1')

    def test_camera(self):
        x = self.base.copy()
        x[::2] += 1
        obs = forward(x)
        self.assertTrue(np.all(obs[~glare()] == 161))
        self.assertTrue(np.all(obs[glare()] == 255))
        x[np.repeat(np.repeat(glare(), 2, 0), 2, 1)] = 0
        np.testing.assert_array_equal(forward(x), obs)

    def test_replay(self):
        obs = forward(self.base)
        pictures, mode = generate(obs, self.bank, 3)
        self.assertEqual(mode, 'hypotheses')
        self.assertEqual(len(pictures), 3)
        self.assertFalse(np.array_equal(*pictures[:2]))
        for q in pictures:
            np.testing.assert_array_equal(forward(q), obs)

    def test_factored_and_learned(self):
        obs = forward(self.base)
        b = recover_visible(obs)
        field = residuals(self.bank)
        for z in render(b, field, [1, 3]):
            np.testing.assert_array_equal(forward(z), obs)
        for z in conditioned(b, train(self.bank), [0, 2], .45):
            np.testing.assert_array_equal(forward(z), obs)

    def test_no_eyes_on_dark_layer(self):
        x = self.base.copy()
        for c in (190, 322):
            x[185:290, c-60:c+60] = 15
        obs = forward(x)
        self.assertTrue(dark_support(obs))
        pool, mode = generate(obs, None)
        self.assertEqual(mode, 'opaque')
        np.testing.assert_array_equal(forward(pool[0]), obs)
        self.assertLess(pool[0][AREA][72, 86].max(), 30)

    def test_reject(self):
        with self.assertRaises(ValueError):
            generate(self.base[::2, ::2], self.bank)
        with self.assertRaises(ValueError):
            generate(forward(self.base), self.bank, 0)