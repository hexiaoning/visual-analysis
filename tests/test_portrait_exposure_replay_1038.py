import unittest

import numpy as np

from portrait_exposure_replay_1038 import choose, low_band, project, replay


class ExposureTest(unittest.TestCase):
    def test_linear_light_and_endpoints(self):
        a = np.array([[[[0, 0, 0]]], [[[255, 255, 255]]]], dtype=np.uint8)
        self.assertEqual(replay(a).tolist(), [[[186, 186, 186]]])
        np.testing.assert_array_equal(project(a, replay(a)), a)
        out = project(a, np.uint8([[[0, 255, 220]]]))
        self.assertTrue((out[..., 0] == 0).all())
        self.assertTrue((out[..., 1] == 255).all())
        self.assertEqual(int(out[1, 0, 0, 2]), 255)
        self.assertGreater(int(out[0, 0, 0, 2]), 0)

    def test_order_and_replay(self):
        rng = np.random.default_rng(1038)
        a = rng.integers(0, 256, (16, 32, 32, 3), dtype=np.uint8)
        b = rng.integers(0, 256, a.shape[1:], dtype=np.uint8)
        out = project(a, b)
        self.assertLessEqual(np.abs(replay(out).astype(int) - b).max(), 1)
        self.assertTrue((out[0][a[0] < a[1]] <= out[1][a[0] < a[1]]).all())
        self.assertGreater(np.abs(replay(a).astype(int) - b).mean(), 30)

    def test_no_artificial_diversity(self):
        a = np.arange(48, dtype=np.uint8).reshape(4, 4, 3)
        x = np.repeat(a[None], 16, axis=0)
        np.testing.assert_array_equal(project(x, 255-a), 255-x)

    def test_low_band_ignores_alternating_error(self):
        x = np.full((2, 32, 32, 3), 100, dtype=np.uint8)
        b = np.full_like(x[0], 160)
        b[::2] = 120
        np.testing.assert_array_equal(low_band(x, b, 3., .5), x + 20)
        with self.assertRaises(ValueError):
            low_band(x, b, 1, 2)

    def test_all_pairs_required(self):
        self.assertEqual(choose([None] * 16, []), [])
        self.assertEqual(choose([None, .8, .9], []), [2])
        self.assertEqual(choose([.8, .9, .95], [(0, 1), (1, 2)]), [1, 2])
        self.assertEqual(choose([1, .1, .1, .1], [(0, 1), (1, 2), (1, 3), (2, 3)]), [1, 2, 3])
        self.assertEqual(choose([.9] * 16, [(0, 15)]), [0, 15])
        with self.assertRaises(ValueError):
            choose([.9], [(0, 1)])

    def test_reject_bad_inputs(self):
        a = np.zeros((2, 4, 4, 3), dtype=np.uint8)
        with self.assertRaises(ValueError):
            project(a, a[0, :2])
        with self.assertRaises(ValueError):
            replay(a.astype(float))
        with self.assertRaises(ValueError):
            replay(a[:0])