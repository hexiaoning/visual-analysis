import unittest

import numpy as np

from portrait_band_fusion_1129 import alternatives, fuse, retry
from portrait_strip_camera_1119 import observe


class BandFusionTests(unittest.TestCase):
    def test_exact_sensor_replay(self):
        rng = np.random.default_rng(1129)
        prior = rng.integers(0, 256, (512, 512, 3), dtype=np.uint8)
        obs = rng.integers(0, 256, (128, 32, 3), dtype=np.uint8)
        a = fuse(obs, prior.mean(-1), prior)
        bank = alternatives(obs, a)
        self.assertEqual(len(bank), 5)
        for x in bank:
            np.testing.assert_array_equal(observe(x), obs)

    def test_constant(self):
        prior = np.full((512, 512, 3), 88, 'uint8')
        np.testing.assert_array_equal(fuse(observe(prior), prior.mean(-1), prior), prior)

    def test_invalid(self):
        prior = np.full((512, 512, 3), 88, 'uint8')
        with self.assertRaises(ValueError):
            alternatives(observe(prior)+1, prior)
        with self.assertRaises(ValueError):
            fuse(observe(prior), np.full((512, 512), np.nan), prior)

    def test_retry(self):
        prior = np.full((512, 512, 3), 88, 'uint8')
        obs = observe(prior)
        for q in retry(obs, prior, prior):
            np.testing.assert_array_equal(observe(q), obs)
        with self.assertRaises(ValueError):
            retry(obs, prior, prior+1)