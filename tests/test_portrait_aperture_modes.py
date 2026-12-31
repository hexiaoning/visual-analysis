import unittest
import numpy as np
from portrait_aperture_modes import basis, endpoints, propose, select


class ApertureModesTest(unittest.TestCase):
    def test_exact_replay(self):
        image = np.random.default_rng(42).integers(0, 256, (512, 512, 3), dtype=np.uint8)
        bank = propose(image)
        self.assertEqual(bank.shape, (33, 512, 512, 3))
        np.testing.assert_array_equal(bank[0], image)
        for a, b in zip(bank[1::2], bank[2::2]):
            np.testing.assert_array_equal(a.astype(int)+b, 2*image.astype(int))
            self.assertFalse(np.array_equal(a, b))

    def test_clipping_preserves_chroma(self):
        x = np.array([[[3, 200, 254], [100, 0, 150]]], dtype='uint8')
        a, b = endpoints(x, np.array([[10., -40.]]))
        self.assertEqual(a.tolist(), [[[4, 201, 255], [100, 0, 150]]])
        self.assertEqual(b.tolist(), [[[2, 199, 253], [100, 0, 150]]])

    def test_constant_exposure(self):
        self.assertFalse(basis(np.full((512, 512, 3), 60, np.uint8)).any())

    def test_invalid(self):
        with self.assertRaises(ValueError):
            basis(np.zeros((32, 32, 3), np.uint8))
        with self.assertRaises(ValueError):
            endpoints(np.zeros((1, 1, 3), np.uint8), np.array([[np.nan]]))

    def test_rank(self):
        flat = np.full((512, 512, 3), 128, np.uint8)
        edge = flat.copy()
        edge[:, 256:] = 225
        self.assertEqual(select([flat, edge], [1, 1], [1, 1]), 1)
        self.assertEqual(select([flat, edge], [1, 0], [1, 1]), 0)
        self.assertEqual(select([flat, flat], [1, 1], [1, 1]), 0)
        with self.assertRaises(ValueError):
            select([flat], [1], [])
