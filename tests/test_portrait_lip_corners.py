import unittest
from unittest.mock import patch

import cv2
import numpy as np

import portrait_lip_corners as model
from test_portrait_aperture_guides import landmarks


def observe(pic):
    sums = pic.reshape(32, 16, 32, 16, 3).sum(axis=(1, 3))
    return ((sums+128)//256).astype('u1')


class TestCorners(unittest.TestCase):
    def test_motion(self):
        anchor = np.zeros((512, 512, 3), 'u1')
        for x in (196, 316):
            cv2.circle(anchor, (x, 363), 4, (255,)*3, -1)
        signs = set()
        for pic, (spread, rise) in model.proposals(anchor, landmarks()):
            y, x = np.nonzero(pic[..., 0] > 127)
            self.assertGreater((x[x > 256].mean()-316)*spread, 0)
            self.assertLess((x[x < 256].mean()-196)*spread, 0)
            self.assertLess((y.mean()-363)*rise, 0)
            signs.add((np.sign(spread), np.sign(rise)))
        self.assertEqual(len(signs), 4)

    def test_replay(self):
        anchor = np.full((512, 512, 3), 145, 'u1')
        cv2.ellipse(anchor, (256, 363), (65, 14), 0, 0, 360, (53, 80, 97), -1)
        cv2.line(anchor, (230, 363), (282, 363), (220,)*3, 5)
        before = anchor.copy()
        raw = observe(anchor)
        with patch.object(model.geometry, 'locate', return_value=landmarks()):
            rows = list(model.pool(raw, anchor, None))
        self.assertEqual(len(rows), 5)
        np.testing.assert_array_equal(before, anchor)
        for j, pic, cost, _ in rows[1:]:
            np.testing.assert_array_equal(observe(pic), raw)
            np.testing.assert_array_equal(pic[:288], before[:288])
            np.testing.assert_array_equal(pic[:, :112], before[:, :112])
            self.assertGreater(cost, 0.)
            self.assertTrue(np.any(pic != anchor))

    def test_separation(self):
        states = np.zeros((5, 6))
        states[:, 3] = [0., 1.2, 1.3, -1.4, 0.]
        states[4, 5] = 2.
        ids = model.representatives(states, [0, 1, 2, 1, 4], np.ones(5))
        self.assertEqual(ids[0], 0)
        self.assertEqual(len(ids), 3)
        self.assertIn(3, ids)
        self.assertNotIn(4, ids)
        self.assertEqual(model.representatives(states*0., np.zeros(5), np.ones(5)), (0,))
        self.assertEqual(model.representatives(states, np.zeros(5), [1, 2, .7, .6, .5]), (0,))

    def test_invalid(self):
        with self.assertRaises(ValueError):
            model.representatives([[np.nan]*6], [0], [1])
        with self.assertRaises(ValueError):
            list(model.pool(np.zeros((32, 32, 3), 'u1'), np.ones((512, 512, 3), 'u1'), None))
        p = landmarks()
        p[82] = p[76]
        with self.assertRaises(ValueError):
            model._flow(p)
        with self.assertRaises(ValueError):
            model.screen_pool(np.zeros((512, 512, 3), 'u1'), [], None)
