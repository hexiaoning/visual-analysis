import unittest

import cv2
import numpy as np

from portrait_screen_951 import prepare, display, generate, retain, select
from portrait_shared_observation_942 import observe


class TestScreen(unittest.TestCase):
    def test_replay(self):
        rng = np.random.default_rng(9)
        source = rng.integers(0, 256, (512, 512, 3), np.uint8)
        calls = []

        def model(x):
            calls.append(x)
            return cv2.GaussianBlur(x, (0, 0), 2.)

        pics, info = generate(source, model)
        self.assertIs(calls[0], source)
        np.testing.assert_array_equal(calls[1][:, ::-1], calls[2])
        self.assertTrue(0 <= info['suppression'] <= 1)
        for y in [*pics, retain(source, pics[0])]:
            for a, b in zip(cv2.split(source), cv2.split(y)):
                np.testing.assert_array_equal(observe(a, 32, 32), observe(b, 32, 32))

    def test_display_range(self):
        for level in (0, 32, 180, 255):
            x = np.full((512, 512, 3), level, np.uint8)
            a, meta = prepare(x)
            self.assertAlmostEqual(meta['removed'], 0.)
            self.assertEqual(a.dtype, np.uint8)
            y = display(x)
            self.assertEqual(y.dtype, np.uint8)
            self.assertTrue((x == level).all())

    def test_flat_input(self):
        x = np.zeros((512, 512, 3), np.uint8)
        self.assertEqual(select(x, np.stack([x]*3))[0], [])

    def test_bad_input(self):
        with self.assertRaises(ValueError):
            prepare(np.zeros((100, 100, 3), np.uint8))
