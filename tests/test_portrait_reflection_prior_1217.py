import unittest
import cv2
import numpy as np

from portrait_reflection_prior_1217 import (reflection, regional, guide, multiscale,
                                           restore_tone, hypotheses)


class ReflectionTests(unittest.TestCase):
    def setUp(self):
        self.flat = np.full((512, 512, 3), 134, 'u1')

    def test_curved_background(self):
        v, u = np.indices((512, 512))
        base = 130.+.08*(v-220)+.0005*(u-190)**2
        field = 66.*np.exp(-((u-187)**2+(v-223)**2)/98.)
        view = np.repeat(np.rint(base+field)[..., None], 3, axis=-1).astype('u1')
        out, score = reflection(view)
        self.assertGreater(score, .9)
        self.assertLess(np.abs(out[..., 0]-base).max(), 2.)

    def test_constant(self):
        view, score = reflection(self.flat)
        self.assertEqual(score, 0.)
        np.testing.assert_array_equal(view, self.flat)
        pool = np.stack([self.flat]*3)
        np.testing.assert_array_equal(multiscale(view, pool), view)
        np.testing.assert_array_equal(restore_tone(view, view), view)

    def test_local(self):
        rng = np.random.default_rng(12)
        pool = rng.integers(0, 256, size=(3, 512, 512, 3), dtype='u1')
        for out in regional(pool):
            np.testing.assert_array_equal(out[:110], pool[0, :110])
            self.assertFalse(np.array_equal(out, pool[0]))

    def test_invalid(self):
        with self.assertRaises(ValueError):
            guide(self.flat, np.nan)
        with self.assertRaises(ValueError):
            regional(self.flat)
        with self.assertRaises(ValueError):
            hypotheses(self.flat, np.ones((3, 2)), lambda x: x)

    def test_mirror_inverse(self):
        view = self.flat.copy()
        cv2.rectangle(view, (180, 270), (241, 368), (65, 68, 100), -1)
        z, _ = hypotheses(view, np.eye(2, 3), lambda x: x)
        self.assertTrue(all(int(q[301, 202, 0]) < int(q[301, 310, 0]) for q in z))