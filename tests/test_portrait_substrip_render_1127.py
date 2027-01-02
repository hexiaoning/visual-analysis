import unittest

import numpy as np

from portrait_strip_camera_1119 import observe
from portrait_substrip_render_1127 import guided, render


class RenderTests(unittest.TestCase):
    def test_round_trip(self):
        rng = np.random.default_rng(1127)
        color = rng.integers(0, 256, (512, 512, 3), dtype='uint8')
        obs = observe(color)
        est = color.mean(-1)
        for bank in (render(obs, est), guided(obs, est, color)):
            self.assertEqual(bank.shape, (10, 512, 512, 3))
            for q in bank:
                np.testing.assert_array_equal(observe(q), obs)

    def test_invalid(self):
        obs = np.zeros((128, 32, 3), 'uint8')
        with self.assertRaises(ValueError):
            render(obs, np.full((512, 512), np.nan))
        with self.assertRaises(ValueError):
            guided(obs, np.zeros((512, 512)), obs)

    def test_complete_pair(self):
        from portrait_substrip_render_1127 import balanced
        report = dict(scores=[1.]*10, coherence=[1.]*10, directional=[[2, 3], [0, 2]])
        self.assertEqual(balanced(report, .5), [2, 3])
        report['directional'].append([0, 3])
        self.assertEqual(balanced(report, .5), [0, 2, 3])
        report['coherence'][2] = .3
        self.assertEqual(balanced(report, .5), [0])
        report['scores'] = [None]*10
        self.assertEqual(balanced(report, .5), [])