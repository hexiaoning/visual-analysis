import unittest

import numpy as np

from portrait_lift_944 import fit, propose


class TestLift(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        train = np.random.default_rng(10).uniform(0, 255, (48, 64, 64)).astype('f')
        cls.model = fit(train)

    def test_replay_all_levels(self):
        codes = np.arange(256, dtype=np.uint8).reshape(16, 16) % 32
        y = propose(codes, self.model)
        self.assertEqual(y.shape, (9, 32, 32))
        self.assertEqual(y.dtype, np.uint8)
        actual = y.reshape(9, 16, 2, 16, 2).sum((2, 4))
        np.testing.assert_array_equal(actual//32, np.broadcast_to(codes, actual.shape))
        self.assertGreater(np.count_nonzero(y[1] != y[5]), 20)

    def test_saturation(self):
        model = dict(self.model)
        model['weights'] = model['weights']*2000.
        for k in (0, 1, 29, 31):
            y = propose(np.full((16, 16), k, np.uint8), model)
            self.assertTrue((y.reshape(9, 16, 2, 16, 2).sum((2, 4))//32 == k).all())

    def test_deterministic(self):
        x = np.full((16, 16), 13, np.uint8)
        np.testing.assert_array_equal(propose(x, self.model), propose(x, self.model))

    def test_invalid(self):
        with self.assertRaises(ValueError):
            propose(np.full((16, 16), 32, np.uint8), self.model)
        with self.assertRaises(ValueError):
            fit(np.full((50, 64, 64), np.nan))
