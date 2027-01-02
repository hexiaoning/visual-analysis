import unittest

import numpy as np

from portrait_patch_net_1206 import branch, camera_for, crops, forward, fuse, train, shortlist


class PatchTest(unittest.TestCase):
    def test_learning(self):
        x = np.random.default_rng(28).normal(size=(400, 25)).astype('f')
        y = np.tile(x[:, :4], (1, 16))
        before = forward(x, train(x, y, 0))[2]
        after = forward(x, train(x, y, 20))[2]
        self.assertLess(np.mean((after-y)**2), np.mean((before-y)**2))

    def test_every_branch_replays(self):
        rng = np.random.default_rng(8)
        pool = rng.integers(64, 190, (3, 512, 512, 3), dtype=np.uint8)
        obs = np.zeros((64, 64, 3), 'u1')
        cam = camera_for(obs)
        obs = cam.forward(pool[0])
        weights = train(np.zeros((1, 25)), np.zeros((1, 64)), 0)
        with self.assertRaises(ValueError):
            list(fuse(obs, pool, weights))
        second = cam.project_smooth(obs, pool[1])
        merged = list(fuse(obs, [pool[0], second], weights))
        lib = np.stack([crops(z) for z in pool])
        variants = list(branch(obs, merged[1], lib))
        self.assertEqual(len(merged)+len(variants), 5)
        for z in merged+variants:
            np.testing.assert_array_equal(cam.forward(z), obs)
        with self.assertRaises(ValueError):
            list(branch(obs, merged[1], lib[:1]))

    def test_no_duplicates(self):
        z = np.full((512, 512, 3), 120, 'u1')
        obs = z[::8, ::8].copy()
        vectors = np.tile([1., 0.], (11, 1))
        self.assertEqual(shortlist(obs, [z]*11, np.ones(11), vectors), [7])
        self.assertEqual(shortlist(obs, [z]*11, np.zeros(11), vectors), [])
        with self.assertRaises(ValueError):
            shortlist(obs, [z]*11, np.ones(11), vectors*2)