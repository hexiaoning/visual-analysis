import unittest

import numpy as np

from portrait_velocity_transfer_1076 import learn, match, generate


class VelocityTransfer(unittest.TestCase):
    def test_time_reversal(self):
        frames = np.random.default_rng(2).integers(256, size=(5, 512, 512), dtype='uint8')
        v = np.ones((512, 512), 'f')
        a = learn(frames, v)
        np.testing.assert_allclose(a, -learn(frames[[0, 4, 3, 2, 1]], v), atol=.0001)
        self.assertTrue((learn(frames, v*0) == 0).all())

    def test_path_orientation(self):
        paths = np.array([[1, 2], [3, 4], [-5, -6], [7, 8]])
        bank = np.random.default_rng(2).normal(size=(4, 16, 16, 6))
        a, ids = match(np.array([4, 4]), paths, bank)
        b, rev = match(np.array([4, 4]), -paths, -bank)
        np.testing.assert_array_equal(ids, rev)
        np.testing.assert_allclose(a, b)
        with self.assertRaises(ValueError):
            match(np.ones(2), paths[:2], bank)

    def test_pair_sum(self):
        rng = np.random.default_rng(4)
        x = rng.integers(256, size=(512, 512, 3), dtype='uint8')
        valid = np.ones(x.shape[:2], 'f')
        valid[:150] = 0
        pics, _ = generate(x, x, valid, rng.normal(size=(4, 2)),
                           rng.normal(size=(4, 16, 16, 6)).astype('f'))
        for a, b in zip(pics[1::2], pics[2::2]):
            np.testing.assert_array_equal(a.astype(int)+b, 2*x.astype(int))
            np.testing.assert_array_equal(a[:150], x[:150])