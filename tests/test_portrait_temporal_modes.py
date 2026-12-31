import unittest

import numpy as np

from portrait_temporal_modes import sequence_loss, sequence_targets, textured, trajectories


class TemporalModeTest(unittest.TestCase):
    def test_loss(self):
        rng = np.random.default_rng(870)
        y = rng.normal(size=(10, 4, 20))
        x = rng.normal(size=y.shape)
        v = rng.normal(size=y.shape)
        h = 1.e-6
        fd = (sequence_loss(x+h*v, y)[0]-sequence_loss(x-h*v, y)[0])/(2*h)
        self.assertAlmostEqual(fd, float(np.sum(sequence_loss(x, y)[1]*v)), places=6)
        self.assertEqual(sequence_loss(y, y)[0], 0.)

    def test_static_sequence(self):
        x, y = sequence_targets(np.full((4, 192, 192), 64., 'f'))
        self.assertEqual(x.shape, (4, 1024, 51))
        np.testing.assert_allclose(x, 0., atol=.0001)
        np.testing.assert_allclose(y, 0., atol=.0001)

    def test_single_observation(self):
        obs = np.full((32, 32, 3), 95, 'uint8')
        w = [np.ones(s, 'f')*.05 for s in ((51, 4), (4,), (4, 4), (4,), (4, 20), (20,))]
        modes = list(trajectories(obs, w))
        self.assertEqual(len(modes), 9)
        texture = modes[0].copy()
        texture[::2] += 9
        texture[1::2] -= 9
        bank = list(textured(obs, modes, texture, 5.))
        self.assertEqual(len(bank), 9)
        for p in modes+bank:
            total = p.reshape(32, 16, 32, 16, 3).sum((1, 3))
            np.testing.assert_array_equal((total+128)//256, obs)
        with self.assertRaises(ValueError):
            list(textured(obs, modes, texture+2, 1.))

    def test_invalid(self):
        with self.assertRaises(ValueError):
            sequence_loss(np.ones((4, 20)), np.ones((4, 20)))
        with self.assertRaises(ValueError):
            sequence_targets(np.full((4, 192, 192), np.nan, 'f'))