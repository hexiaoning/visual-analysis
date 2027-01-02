import unittest

import numpy as np

from portrait_phase_span_1128 import bounded, choose, sweep, transport
from portrait_strip_camera_1119 import observe


class SpanTests(unittest.TestCase):
    def test_replay(self):
        rng = np.random.default_rng(1128)
        x = rng.integers(0, 256, (512, 512, 3), dtype='uint8')
        obs = observe(x)
        for z in (sweep(obs, x, x), transport(obs, x, x), bounded(obs, x)):
            np.testing.assert_array_equal(z[0], x)
            for q in z:
                np.testing.assert_array_equal(observe(q), obs)

    def test_projection_required(self):
        x = np.zeros((512, 512, 3), 'uint8')
        obs = observe(x)+1
        with self.assertRaises(ValueError):
            bounded(obs, x)
        for fn in [sweep, transport]:
            with self.assertRaises(ValueError):
                fn(obs, x, x)

    def test_edges_and_scale(self):
        data = dict(scores=[1.]*14, coherence=[1.]*14,
                    directional=[[0, 2], [0, 3], [0, 6], [0, 9], [6, 9]])
        self.assertEqual(choose(data, .5), [0, 6, 9])
        data['directional'].append([2, 3])
        self.assertEqual(choose(data, .5), [0, 2, 3])
        data['coherence'][2] = .3
        self.assertEqual(choose(data, .5), [0, 6, 9])
        data['scores'][6] = None
        self.assertEqual(choose(data, .5), [0])
        data['scores'][0] = np.nan
        with self.assertRaises(ValueError):
            choose(data, .5)