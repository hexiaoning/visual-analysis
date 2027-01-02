import unittest

import numpy as np
from scipy.sparse import eye

from portrait_proximal_1074 import project


class Proximal(unittest.TestCase):
    def setUp(self):
        self.op = eye(64, dtype='f', format='csr')
        self.y = np.full((8, 8), 120, 'f')
        self.valid = np.ones_like(self.y)

    def test_noise_floor(self):
        q = self.y+2
        x = project(self.y, q, self.op, self.valid, .1, 2.5)
        np.testing.assert_allclose(x, q, atol=.001)

    def test_masked_solution(self):
        self.valid[:4] = 0
        q = self.y+12
        x = project(self.y, q, self.op, self.valid, .25, 2.)
        np.testing.assert_allclose(x[:4], 132., atol=.001)
        np.testing.assert_allclose(x[4:], 124., atol=.001)

    def test_invalid(self):
        for weight, noise in [(0, 3), (1, -1), (1, np.nan)]:
            with self.assertRaises(ValueError):
                project(self.y, self.y, self.op, self.valid, weight, noise)