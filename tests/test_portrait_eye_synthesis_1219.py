import unittest
import cv2
import numpy as np

from portrait_eye_synthesis_1219 import (AREA, adjust, candidates, forward, guide,
                                          recover_visible, select, support)


class GuidedTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cv2.setNumThreads(1)
        rng = np.random.default_rng(1219)
        cls.frame = rng.integers(100, 220, (512, 512, 3), dtype='u1')
        cls.obs = forward(cls.frame)
        cls.base = recover_visible(cls.obs)
        cls.pool = candidates(cls.obs, lambda x: x)

    def test_visible_pixels_locked(self):
        mask = np.zeros((512, 512), bool)
        mask[AREA] = support()
        self.assertEqual(len(self.pool), 3)
        self.assertFalse(np.array_equal(self.pool[0], self.pool[1]))
        for q in self.pool:
            np.testing.assert_array_equal(forward(q), self.obs)
            np.testing.assert_array_equal(q[~mask], self.base[~mask])

    def test_pose(self):
        p = np.zeros((98, 2), 'f')
        for j, c in ((60, 191), (68, 314)):
            p[j:j+8] = [c, 233]
            p[j, 0] -= 25
            p[j+4, 0] += 25
        z = adjust(self.obs, self.pool, p)
        self.assertFalse(np.array_equal(z, self.pool))
        for q in z:
            np.testing.assert_array_equal(forward(q), self.obs)

    def test_dark(self):
        x = self.frame.copy()
        x[200:292, 115:397] = 18
        z = candidates(forward(x), lambda _: self.fail('unnecessary decode'))
        self.assertEqual(len(z), 1)

    def test_select(self):
        z = self.pool[[0, 0]]
        self.assertEqual(select(self.obs, z, lambda _: 2., lambda _: .8)[0], [0])
        self.assertEqual(select(self.obs, z, lambda _: 0., lambda _: .8)[0], [])
        z[0, :4] = 0
        with self.assertRaises(ValueError):
            select(self.obs, z, lambda _: 1., lambda _: .9)

    def test_reject(self):
        with self.assertRaises(ValueError):
            guide(self.frame, 5, np.nan)
        with self.assertRaises(ValueError):
            adjust(self.obs, self.pool, np.zeros((68, 2)))
        with self.assertRaises(ValueError):
            candidates(self.obs, lambda pic: pic[:200])

    def test_single_input(self):
        from portrait_eye_synthesis_1219 import propose
        pool, report = propose(self.obs, lambda x: x, lambda _: 1., lambda _: .85)
        self.assertGreater(len(pool), 0)
        np.testing.assert_array_equal(pool, self.pool[report['ids']])