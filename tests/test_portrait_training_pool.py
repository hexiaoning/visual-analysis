import unittest

import numpy as np

from portrait_training_pool import TrainingPool, variation


class PoolTest(unittest.TestCase):
    def setUp(self):
        self.x = np.arange(5, dtype=np.uint8).reshape(5, 1, 1)
        self.pool = TrainingPool(['rb-00000'], [('rb-00001-1234', self.x)])

    def test_holdout_and_repeated_planes(self):
        with self.assertRaises(ValueError):
            self.pool.include('rb-00001-2222', self.x+5)
        self.assertFalse(self.pool.include('rb-00000-1234', self.x+4))
        self.assertTrue(self.pool.include('rb-00000-1234', self.x+5))
        self.assertFalse(self.pool.include('rb-00000-1234', self.x+10))
        self.assertEqual(self.pool.counts['rb-00000'], 1)

    def test_registration_changes(self):
        x = np.tile(self.x, (2, 1, 224, 224))
        x[0, 1:] = 55
        np.testing.assert_allclose(variation(x), [0, np.std([1, 2, 3, 4])])
        with self.assertRaises(ValueError):
            variation(x[:, :4])
