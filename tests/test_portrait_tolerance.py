import unittest

import numpy as np

from portrait_tolerance import common_detail, relax


class TestTolerance(unittest.TestCase):
    def setUp(self):
        self.seq = np.full((4, 512, 512, 3), 110, np.uint8)

    def test_small_signal_not_amplified(self):
        delta = np.ones((512, 512))
        np.testing.assert_array_equal(relax(self.seq, delta), self.seq+1)
        np.testing.assert_array_equal(relax(self.seq, delta, 0), self.seq)

    def test_tiles_and_channel_limits(self):
        self.seq[0, 10, 10, 2] = 254
        self.seq[3, 10, 11, 1] = 2
        delta = np.full((512, 512), -90.)
        delta[:32, :32] = 0.
        delta[10, 10:12] = [7., -9.]
        out = relax(self.seq, delta, 3)
        self.assertEqual(out[0, 10, 10, 2], 255)
        self.assertEqual(out[3, 10, 11, 1], 0)
        self.assertTrue((out[:, 32:] == 107).all())

    def test_temporal_difference_and_budget(self):
        rng = np.random.default_rng(0)
        seq = rng.integers(0, 256, self.seq.shape, dtype=np.uint8)
        update = relax(seq, rng.normal(0., 25., (512, 512)), 2).astype(int)-seq
        self.assertFalse(np.ptp(update, axis=(0, 3)).any())
        tiles = np.abs(update[0, :, :, 0]).reshape(16, 32, 16, 32)
        self.assertLessEqual(tiles.sum(axis=(1, 3)).max(), 2048)

    def test_flat_and_invalid(self):
        gray = self.seq[..., 0].astype(np.float32)
        delta = common_detail(self.seq[0], gray, gray*0)
        np.testing.assert_allclose(delta, 0., atol=5.e-5)
        np.testing.assert_array_equal(relax(self.seq, delta), self.seq)
        with self.assertRaises(ValueError):
            relax(self.seq, gray[0], -1)
        with self.assertRaises(ValueError):
            relax(self.seq, np.full((512, 512), np.nan))
        with self.assertRaises(ValueError):
            common_detail(self.seq[0], gray[:3], gray)
