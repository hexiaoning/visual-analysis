import unittest

import numpy as np

from portrait_shutter_taps import common_detail, taps, replay, quality


class ShutterTapTest(unittest.TestCase):
    def setUp(self):
        self.x = np.random.default_rng(100).uniform(20, 212, (96, 112)).astype('f')

    def test_orientation(self):
        v = np.array([13., -4.])
        np.testing.assert_array_equal(taps(self.x, v), taps(self.x, -v))
        np.testing.assert_array_equal(replay(self.x, v), replay(self.x, -v))
        result = taps(self.x, (0, 0))
        self.assertEqual(result.shape, (8, 96, 112))
        np.testing.assert_array_equal(result[0], self.x)
        self.assertFalse(result[2:].any())

    def test_known_straight_path(self):
        v = (12, 0)
        obs = replay(self.x, v)
        gain, error = quality(obs, self.x, v)
        self.assertGreater(gain, .5)
        self.assertEqual(error, 0.)
        self.assertLess(quality(obs, self.x, (0, 12))[0], gain)
        self.assertEqual(quality(obs, obs, v)[0], 0.)
        expected = sum(self.x[48, 38:51])/13
        self.assertAlmostEqual(obs[48, 44], expected, delta=.0001)

    def test_invalid(self):
        for d in [(49, 0), (1, np.nan), [3]]:
            for fn in (taps, replay):
                with self.assertRaises(ValueError):
                    fn(self.x, d)
        with self.assertRaises(ValueError):
            quality(self.x, self.x[:80], [1, 2])

    def test_outlier_rejection(self):
        base = np.full((512, 512, 3), 60, np.uint8)
        proposals = np.stack([base+d for d in [0, 6, 6, 6, 6, 150]])
        np.testing.assert_array_equal(common_detail(base, proposals), base+6)
        np.testing.assert_array_equal(common_detail(base, proposals[::-1]), base+6)
        with self.assertRaises(ValueError):
            common_detail(base, proposals[:5])
