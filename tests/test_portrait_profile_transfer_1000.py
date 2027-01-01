import unittest
import numpy as np
from portrait_profile_transfer_1000 import design, features, moments, predict


class Profiles(unittest.TestCase):
    def test_flat(self):
        a = np.full((128, 128), 135, 'uint8')
        np.testing.assert_array_equal(predict(a, np.ones((301, 4), 'f')), 0.)

    def test_subsample(self):
        a = np.random.default_rng(1).integers(0, 255, (126, 123), dtype='uint8')
        full = features(a)[0].reshape(*a.shape, -1)
        partial, _, sl = features(a, 5, 12)
        np.testing.assert_allclose(full[sl].reshape(-1, 45), partial, atol=1.e-5)
        self.assertEqual(design(partial).shape[1], 301)

    def test_exact(self):
        a = np.random.default_rng(9).integers(0, 255, (128, 128), dtype='uint8')
        gram, rhs = moments(np.stack([a]*5), 1)
        np.testing.assert_array_equal(rhs, 0.)
        np.testing.assert_allclose(gram, gram.T)

    def test_bad(self):
        with self.assertRaises(ValueError):
            features(np.ones((128, 128), 'f'))
        with self.assertRaises(ValueError):
            predict(np.zeros((128, 128), 'uint8'), np.ones((300, 4), 'f'))