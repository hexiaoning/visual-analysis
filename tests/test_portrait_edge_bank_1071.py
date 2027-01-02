import unittest

import numpy as np

from portrait_edge_bank_1071 import train, apply, profiles


class EdgeBank(unittest.TestCase):
    def test_invalid(self):
        with self.assertRaises(ValueError):
            train([])
        with self.assertRaises(ValueError):
            profiles(np.zeros((512, 512)), None, None)

    def test_unobserved(self):
        with self.assertRaises(ValueError):
            train([(np.zeros((5, 512, 512), 'uint8'), np.zeros((512, 512)))])

    def test_order_and_constant(self):
        x = np.zeros((512, 512), 'uint8')
        x[:, 256:] = 150
        frames = np.stack([np.roll(x, i, axis=1) for i in [0, -6, -2, 2, 6]])
        valid = np.ones_like(x)
        a = train([(frames, valid)])
        b = train([(frames[[0, 4, 3, 2, 1]], valid)])
        np.testing.assert_allclose(a, b, atol=1.e-4)
        z = np.full((512, 512, 3), 100, 'uint8')
        self.assertTrue((apply(z, a) == 100).all())
        out = apply(np.repeat(x[..., None], 3, axis=2), a)
        self.assertEqual(out.shape, (6, 512, 512, 3))
        self.assertTrue(np.any(out[2] != out[3]))