import unittest
from unittest.mock import patch

import cv2
import numpy as np

import portrait_joint_views as joint
from test_portrait_aperture_guides import landmarks
from test_portrait_lip_corners import observe


def calibration():
    rng = np.random.default_rng(696)
    x = rng.normal(size=(40, 6))
    y = x+rng.normal(size=x.shape)*.48
    u = rng.normal(size=(96, 6))
    v = .5*u
    return joint.fit(x, y, u, v)


class JointViewsTest(unittest.TestCase):
    def test_calibration(self):
        model = calibration()
        ref = np.array([3., 5., 6., 9., .1, .7])
        targets = joint.support(ref, model)
        self.assertEqual(targets.shape, (77, 6))
        self.assertTrue(np.all(targets[:, [0, 4]] >= 0.))
        self.assertGreater(targets[:, 3].std(), .1)
        self.assertTrue(np.all(np.diag(model['inverse']) > 1.))
        with self.assertRaises(ValueError):
            joint.support(ref, dict(model, cov=np.zeros((6, 6))))
        with self.assertRaises(ValueError):
            joint.fit(*([np.zeros((5, 6))]*4))

    def test_replay_and_separation(self):
        anchor = np.full((512, 512, 3), 128, 'u1')
        for x in [192, 320]:
            cv2.ellipse(anchor, (x, 240), (22, 6), 0, 0, 360, (45,)*3, -1)
        cv2.ellipse(anchor, (256, 363), (66, 10), 0, 0, 360, (68,)*3, -1)
        raw = observe(anchor)
        decoded = [(anchor.copy(), 0.) for _ in range(3)]
        model = calibration()
        with patch.object(joint.geometry, 'locate', return_value=landmarks()):
            rows = list(joint.expand(raw, decoded, model, None))
            rows.extend(joint.supplement(raw, decoded, None))
            # With identical measured shapes, keep only the anchor.
            self.assertEqual(joint.select(rows, [0., 0., 0.], model, None)[0], (0,))
        self.assertEqual(len(rows), 12)
        for pic, src, target, cost, step in rows:
            np.testing.assert_array_equal(observe(pic), raw)
            self.assertIn(src, range(3))
            self.assertGreaterEqual(cost, 0.)
        self.assertFalse(np.array_equal(rows[-1][0], rows[-2][0]))
        for pic, _ in decoded:
            np.testing.assert_array_equal(pic, anchor)
        with self.assertRaises(ValueError):
            list(joint.expand(raw, decoded[:1], model, None))

    def test_budget_extremes_and_rejection(self):
        model = calibration()
        z = np.zeros((6, 6))
        z[1, 3] = .02
        z[2, 5] = 1.9
        z[3, 5] = -1.9
        z[4, 5] = 1.95
        z[5, 3] = -5.
        keep = joint.choose(z, [0, 1, 2, 3, 4], model, budget=3)
        self.assertEqual(len(keep), 3)
        self.assertIn(0, keep)
        self.assertIn(3, keep)
        self.assertIn(keep[1] if keep[1] != 3 else keep[2], (2, 4))
        self.assertEqual(joint.choose(z, range(6), model, mandatory=(0, 2), budget=2), (0, 2))
        with self.assertRaises(ValueError):
            joint.choose(z, [0, 2, 6], model)
        with self.assertRaises(ValueError):
            joint.choose(z, [0], model, budget=0)
        with self.assertRaises(ValueError):
            list(joint.drafts(np.zeros((31, 32, 3), 'u1'), None, None))

    def test_decoding_observation_only(self):
        raw = np.full((32, 32, 3), 127, 'u1')
        raw[14, 11] = 212
        original = raw.copy()
        def restore(pic, _):
            return cv2.resize(pic, (512, 512), interpolation=cv2.INTER_NEAREST)
        with patch('portrait_detail_branches.restore', side_effect=restore):
            decoded = list(joint.views(raw, None, lambda x: x))
        self.assertEqual(len(decoded), 3)
        for pic, _ in decoded:
            np.testing.assert_array_equal(observe(pic), original)
        np.testing.assert_array_equal(raw, original)
