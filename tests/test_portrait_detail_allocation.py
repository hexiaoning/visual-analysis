import unittest
import numpy as np
from portrait_detail_allocation import allocate, anchor_detail
from portrait_conditional_detail import render


class AllocationTest(unittest.TestCase):
    def test_reference_baseline(self):
        rng = np.random.default_rng(897)
        x, y = rng.integers(0, 256, (2, 512, 512, 3), dtype=np.uint8)
        coef = rng.normal(size=(2, 3, 36, 2)).astype('f')
        np.testing.assert_array_equal(allocate(x, y, coef)[0], render(x, y, coef)[1])

    def test_flat(self):
        x = np.full((512, 512, 3), 100, np.uint8)
        y = np.full_like(x, 150)
        result = anchor_detail(x, y)
        self.assertTrue((result[0] == y).all())
        self.assertTrue((result[1:] == x).all())

    def test_shift(self):
        rng = np.random.default_rng(1)
        x = rng.integers(10, 245, (512, 512, 3), dtype=np.uint8)
        y = np.roll(x, 5, axis=1)
        aligned = anchor_detail(x, y)[0]
        def error(p):
            return np.mean(abs(p.astype('f')-x)[120:390, 120:390])
        self.assertLess(error(aligned), error(y))

    def test_invalid_weights(self):
        with self.assertRaises(ValueError):
            allocate(None, None, np.zeros((2, 36, 2)))
