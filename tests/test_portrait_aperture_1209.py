import unittest

import numpy as np
from portrait_aperture_1209 import aperture_map, camera_for, proposals, stabilize, retain


class ApertureTest(unittest.TestCase):
    def test_column_order(self):
        z = np.random.default_rng(2).integers(0, 256, (512, 512, 3), dtype=np.uint8)
        for sign in (-1, 1):
            coords = aperture_map(z, sign)
            self.assertTrue((np.diff(coords[..., 1], axis=0) > 0).all())
            self.assertLess(float(abs(coords[..., 1] - np.arange(512)[:, None]).max()), 10.)
            np.testing.assert_array_equal(coords[0, :, 0], np.arange(512))
        with self.assertRaises(ValueError):
            aperture_map(z, 0)

    def test_independent_replay(self):
        for n in (32, 64):
            obs = np.random.default_rng(1).integers(25, 215, (n, n, 3), dtype=np.uint8)
            cam = camera_for(obs)
            pool = list(proposals(obs, lambda x: x))
            fixed = list(stabilize(obs, pool))
            self.assertEqual(len(fixed), 3)
            np.testing.assert_array_equal(pool[0], fixed[0])
            for z in pool + fixed:
                np.testing.assert_array_equal(cam.forward(z), obs)
            with self.assertRaises(ValueError):
                list(stabilize(obs, [pool[0], pool[1], 255-pool[2]]))

    def test_duplicate_and_quality(self):
        obs = np.full((32, 32, 3), 100, 'u1')
        pic = np.full((512, 512, 3), 100, 'u1')
        def pick(q):
            return retain(obs, [pic]*3, q, np.ones((3, 3)), .24, .046)
        self.assertEqual(pick([1, 2, 3]), [0])
        self.assertEqual(pick([0, 2, 3]), [2])
        self.assertEqual(pick([0, 0, 0]), [])
        with self.assertRaises(ValueError):
            pick([1, np.nan, 3])