import unittest

import numpy as np

from portrait_complement_1077 import fuse


class Complement(unittest.TestCase):
    def setUp(self):
        self.x = np.full((512, 512, 3), 128, 'uint8')
        self.model = np.zeros((25, 6), 'f')

    def test_flat_endpoint_rejects_unrelated_texture(self):
        noise = np.random.default_rng(77).integers(256, size=self.x.shape, dtype='uint8')
        np.testing.assert_array_equal(fuse(self.x, self.x, noise, self.model), self.x)

    def test_dc_preserved(self):
        x = self.x.copy()
        x[230:260] = 80
        a = fuse(x, x, x, self.model)
        b = fuse(x+10, x+10, x+10, self.model)
        np.testing.assert_allclose(a+10, b, atol=1)

    def test_reject_invalid(self):
        with self.assertRaises(ValueError):
            fuse(self.x, self.x, self.x, self.model[:20])
        with self.assertRaises(ValueError):
            fuse(self.x, self.x[..., 0], self.x, self.model)