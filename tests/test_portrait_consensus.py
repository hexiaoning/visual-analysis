import unittest

import numpy as np

from portrait_consensus import consensus, seven, translate


class ConsensusTest(unittest.TestCase):
    def test_rotation_and_length(self):
        grid = np.zeros((9, 9, 3), 'f')
        grid[..., 0] = grid[..., 2] = 7.
        a = [[0, -2, 640], [2, 0, -100]]
        np.testing.assert_allclose(consensus(grid, a), [0, 14])
        np.testing.assert_allclose(consensus(grid*0, a), 0.)
        np.testing.assert_allclose(consensus(grid*100, a), [0, 64])
        with self.assertRaises(ValueError):
            consensus(grid, np.zeros((2, 3)))

    def test_time_reversal(self):
        im = np.random.default_rng(854).integers(0, 256, (87, 91, 3), dtype='uint8')
        for bounded in (True, False):
            states, replay = seven(im, [10, 3], bounded=bounded)
            reverse, other = seven(im, [-10, -3], bounded=bounded)
            np.testing.assert_allclose(states, reverse[::-1], atol=1)
            np.testing.assert_allclose(replay, other, atol=.001)
            np.testing.assert_array_equal(seven(im, [0, 0], bounded=bounded)[0][0], im)

    def test_discrete_camera(self):
        x = np.arange(160)
        src = np.tile(120+80*np.cos(x*np.pi/10), (64, 1)).astype('f')
        blur = sum(translate(src, np.array([i, 0])) for i in range(-3, 4))/7.
        obs = np.repeat(np.rint(blur).astype('uint8')[..., None], 3, axis=2)
        states, replay = seven(obs, [6, 0])
        self.assertLess(np.abs(replay[:, 30:-30, 0]-blur[:, 30:-30]).mean(), 1.)
        self.assertLess(np.abs(states[0][:, 30:-30, 0]-src[:, 27:-33]).mean(), 1.)
        with self.assertRaises(ValueError):
            seven(obs, [0, np.nan])
