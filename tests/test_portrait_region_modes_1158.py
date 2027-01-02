import unittest
import numpy as np
from portrait_region_modes_1158 import bank, support, camera_for


class RegionModes(unittest.TestCase):
    def test_opposed(self):
        a = np.ones((20, 20), dtype='f')*10
        mean, score = support(np.stack([a, -a]))
        self.assertFalse(mean.any() or score.any())
        self.assertGreater(support(np.stack([a, a]))[1].min(), .98)

    def test_shape(self):
        with self.assertRaises(ValueError):
            next(bank(np.zeros((32, 32, 3), 'u1'), np.empty((12,))))

    def test_replay(self):
        obs = np.full((32, 32, 3), 128, 'u1')
        grid = np.full((15, 512, 512, 3), 128, 'u1')
        grid[0, 230:235, 160:220] = 40
        grid[1, 230:235, 160:220] = 216
        z = list(bank(obs, grid))
        self.assertEqual(len(z), 30)
        self.assertTrue(all(camera_for(obs).contains(obs, x) for x in z))
        self.assertGreater(int(z[15][232, 180, 0]), int(z[0][232, 180, 0]))
        self.assertTrue(np.array_equal(z[0][:64], z[15][:64]))