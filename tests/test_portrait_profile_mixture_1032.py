import unittest

import numpy as np

from portrait_profile_mixture_1032 import compose, patches, fit, training, propose


class TestProfiles(unittest.TestCase):
    def test_overlap(self):
        y = np.random.default_rng(2).normal(size=(512, 512)).astype('f')
        sl = np.s_[144:416, 96:416]
        np.testing.assert_allclose(compose(patches(y))[sl], y[sl], atol=1.e-6)

    def test_exclusion(self):
        a = (np.eye(2), np.ones((2, 3)), 10)
        b = (np.eye(2), np.full((2, 3), 7.), 10)
        np.testing.assert_array_equal(fit([('1', a), ('2', b)], '2'), fit([('1', a)], '2'))
        with self.assertRaises(ValueError):
            fit([('1', a)], '1')

    def test_frame_order(self):
        rng = np.random.default_rng(3)
        imgs = rng.integers(0, 256, (5, 512, 512, 3), dtype='uint8')
        one = training(imgs[0], imgs[1:])
        two = training(imgs[0], imgs[:0:-1])
        np.testing.assert_allclose(one[1], two[1], atol=.001)

    def test_no_texture(self):
        p = np.full((512, 512, 3), 111, 'uint8')
        pics = propose(p, p, np.zeros((320, 1280), 'f'))
        self.assertEqual(len(pics), 6)
        for q in pics:
            np.testing.assert_array_equal(q, p)

    def test_invalid(self):
        with self.assertRaises(ValueError):
            training(None, [])

    def test_shared_change_cancels(self):
        from portrait_profile_mixture_1032 import relative_modes
        base = np.full((512, 512, 3), 126, 'uint8')
        out = relative_modes(base, [base]+[base+5]*5)
        for img in out:
            np.testing.assert_array_equal(img, base)
        diff = relative_modes(base, [base, base, base+4, base-4, base, base])
        self.assertGreater(diff[1].mean(), base.mean())
        np.testing.assert_array_equal(diff[1].astype(int)+diff[2], 2*base.astype(int))