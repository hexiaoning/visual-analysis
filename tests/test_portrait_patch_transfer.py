import unittest
import numpy as np
from portrait_patch_transfer import Library, coefficients, blend, describe


class TransferTest(unittest.TestCase):
    def test_identity(self):
        rng = np.random.default_rng(20)
        source = rng.integers(0, 256, (2, 1, 116, 116), dtype=np.uint8)
        lib = Library(np.repeat(source, 5, axis=1))
        x = rng.integers(0, 256, (87, 85, 3), dtype=np.uint8)
        p = lib.generate(x)
        self.assertEqual(p.shape, (9, 87, 85, 3))
        self.assertTrue((p == x).all())

    def test_descriptor_ignores_dc(self):
        x = np.arange(576, dtype='f').reshape(1, 24, 24)
        self.assertTrue(np.array_equal(describe(x)[0], describe(x+20)[0]))

    def test_flat(self):
        data = np.full((1, 5, 124, 124), 96, np.uint8)
        lib = Library(data)
        self.assertTrue((lib.generate(data[0, :3].transpose(1, 2, 0)) == 96).all())

    def test_zero_and_invalid(self):
        w = coefficients(np.zeros((2, 3, 11, 11)))
        x = np.full((512, 512, 3), 80, np.uint8)
        self.assertTrue((blend(x, np.repeat(x[None], 9, axis=0), w) == x).all())
        with self.assertRaises(ValueError):
            coefficients(np.zeros((0, 3, 11, 11)))
        with self.assertRaises(ValueError):
            Library(np.zeros((1, 4, 128, 128), np.uint8))
