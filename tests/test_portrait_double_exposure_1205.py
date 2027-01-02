import unittest

import numpy as np

from portrait_double_exposure_1205 import split


class ExposureTest(unittest.TestCase):
    def test_flat(self):
        self.assertIsNone(split(np.full((512, 512, 3), 80, np.uint8)))

    def test_static_echo(self):
        rng = np.random.default_rng(32)
        source = rng.integers(40, 210, (512, 512, 3), dtype=np.uint8)

        def expose(a, b):
            left = np.roll(a, (-9, 14), (0, 1)).astype('f')
            return np.rint((left + np.roll(b, (9, -14), (0, 1))) / 2)

        image = expose(source, source).astype('uint8')
        (a, b, mean), h, _ = split(image)
        self.assertEqual(h, (28, -18))
        err = lambda x: np.abs(x - image)[60:-60, 60:-60].mean()
        self.assertLess(err(expose(a, b)), err(expose(mean, mean)))

    def test_invalid(self):
        with self.assertRaises(ValueError):
            split(np.zeros((512, 512), np.uint8))