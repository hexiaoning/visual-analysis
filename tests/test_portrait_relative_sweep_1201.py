import unittest

import numpy as np

from portrait_relative_sweep_1201 import accepted, patches, propose, sweep


class RelativeSweep(unittest.TestCase):
    def test_known_motion(self):
        rng = np.random.default_rng(14)
        raw = rng.normal(127, 45, (512, 512, 3))
        for dx, dy in ((4, 1), (0, 5), (-3, 2)):
            sequence = [np.roll(raw, (j*dy, j*dx), axis=(0, 1)) for j in range(-3, 4)]
            mean = np.mean(sequence, 0).clip(0, 255).astype('u1')
            best, local = sweep(mean)
            np.testing.assert_allclose(best, [7*dx, 7*dy], atol=.7)
            np.testing.assert_allclose(local, np.tile(best, (4, 1)), atol=.7)

    def test_flat_input_and_shape(self):
        raw = np.full((512, 512, 3), 97, 'u1')
        out, _, _ = propose(raw)
        np.testing.assert_array_equal(out, np.stack([raw, raw]))
        with self.assertRaises(ValueError):
            patches(raw[:, :300])

    def test_support_and_mutual_difference(self):
        row = dict(clear=True, feature=.9, detector=.8, eye=.9, train=.9, raw_eye=.9,
                   raw_other=.9, match=.95, clarity=2., inner=[.8]*4, periodicity=.02)
        report = dict(rows=[row, row], links=[])
        self.assertEqual(accepted(report, [1]*4, .8), [0])
        report['links'] = [(0, 1)]
        self.assertEqual(accepted(report, [1]*4, .8), [0, 1])
        self.assertEqual(accepted(report, [1]*4, .32), [])
        self.assertEqual(accepted(report, [.2, 1, 1, 1], .8), [])
        self.assertEqual(accepted(report, [1]*4, np.nan), [])