import unittest
import numpy as np
from portrait_edge_profiles_1143 import partial_volume, profiles
from portrait_feature_fidelity_1051 import camera_for


class EdgeProfileTests(unittest.TestCase):
    def test_flat_is_exact(self):
        for size in (32, 64):
            obs = np.full((size, size, 3), [72, 123, 186], dtype=np.uint8)
            out = partial_volume(obs)
            self.assertTrue(np.all(out == obs[0, 0]))

    def test_step_replay_and_subcell_direction(self):
        obs = np.full((32, 32, 3), 30, dtype=np.uint8)
        obs[:, 16] = 80
        obs[:, 17:] = 230
        a = partial_volume(obs)
        self.assertTrue(camera_for(obs).contains(obs, a))
        self.assertGreater(a[256, 271, 0], a[256, 256, 0])
        self.assertGreater(a[256, 270, 0], a[256, 264, 0])

    def test_every_branch_replays(self):
        obs = np.random.default_rng(1143).integers(0, 256, (64, 64, 3), dtype=np.uint8)
        base = partial_volume(obs)
        cam = camera_for(obs)
        count = 0
        for x in profiles(obs, base):
            self.assertTrue(cam.contains(obs, x))
            count += 1
        self.assertEqual(count, 7)

    def test_invalid(self):
        obs = np.zeros((32, 32, 3), dtype=np.uint8)
        for width in [np.nan, 0., 10.]:
            with self.assertRaises(ValueError):
                partial_volume(obs, width)
        with self.assertRaises(ValueError):
            next(profiles(obs, obs))