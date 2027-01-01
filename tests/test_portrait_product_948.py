import unittest

import numpy as np

from portrait_product_948 import Family
from portrait_shared_observation_942 import observe


class TestFamily(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bank = np.random.default_rng(948).integers(0, 256, (4, 512, 512), np.uint8)
        cls.code = observe(cls.bank[0], 4, 3)
        cls.family = Family(cls.code, 3, cls.bank)

    def test_extreme_addresses(self):
        f = self.family
        for a in (0, 1, f.size//3, f.size-1):
            self.assertEqual(f.encode(*f.decode(a)), a)
            np.testing.assert_array_equal(observe(f.render(a), 4, 3), self.code)

    def test_large_integer_roundtrip(self):
        bank = np.broadcast_to(self.bank[:1], (1500, 512, 512))
        f = Family(self.code, 3, bank)
        self.assertGreater(f.size, 2**64)
        self.assertEqual(f.encode(*f.decode(f.size-1)), f.size-1)

    def test_preview(self):
        f = self.family
        for a, view in f.preview(5):
            np.testing.assert_array_equal(view, f.render(a))
        np.testing.assert_array_equal(next(f.preview(1))[1], self.bank[0])

    def test_invalid_index(self):
        f = self.family
        for a in (True, -1, f.size):
            with self.assertRaises(ValueError):
                f.decode(a)
        with self.assertRaises(ValueError):
            f.encode(1, [(0, 0, 11)]*4)
