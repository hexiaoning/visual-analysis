import unittest
from unittest.mock import patch
import numpy as np
import cv2
import portrait_curve_replay_1027 as m


class ProfileMatching(unittest.TestCase):
    def test_smooth(self):
        offsets = np.arange(-12, 13, dtype='f')
        scores = np.zeros((13, 25), 'f')
        scores[:, 15] = .9
        scores[6, 0] = 1.
        np.testing.assert_array_equal(m.path(scores, offsets), np.full(13, 3))
        with self.assertRaises(ValueError):
            m.path(scores, offsets[:-1])

    def test_constant(self):
        x = np.full((512, 512, 3), 94, 'uint8')
        p = np.zeros((98, 2), 'f')
        np.testing.assert_array_equal(m.correct(x, x, p), x)
        with self.assertRaises(ValueError):
            m.correct(x, x, p[:90])

    def test_lash_motion(self):
        x = np.full((512, 512, 3), 190, 'uint8')
        y = x.copy()
        cv2.line(x, (162, 236), (224, 236), (32, 32, 32), 3)
        cv2.line(y, (162, 241), (224, 241), (32, 32, 32), 3)
        p = np.zeros((98, 2), 'f')
        p[60:65] = np.stack([np.linspace(162, 224, 5), np.full(5, 236)], -1)
        out = m.correct(y, x, p)
        self.assertLess(cv2.absdiff(y, out).sum(), .5*cv2.absdiff(x, y).sum())
        np.testing.assert_array_equal(out[:120], x[:120])

    def test_reject_invalid(self):
        with self.assertRaises(ValueError):
            m.path(np.full((3, 4), np.nan), np.arange(4))
        with self.assertRaises(ValueError):
            list(m.curves(np.full((98, 2), np.nan)))

    def test_deduplication(self):
        x = np.full((512, 512, 3), 94, 'uint8')
        with patch.object(m, 'fit', return_value=dict(eye=.8, train=.9)), \
                patch.object(m, 'distinct_views', return_value=lambda i, j: False):
            self.assertEqual(m.choose(x, [x, x], lambda p: .7)['ids'], [0])
            self.assertEqual(m.choose(x, [x, x], lambda p: .1)['ids'], [])

    def test_finish_preserves_periphery(self):
        prior = np.full((512, 512, 3), 110, 'uint8')
        points = np.zeros((98, 2), 'f')
        points[60:68] = (196., 232.)
        points[68:76] = (320., 232.)
        draft = prior.copy()
        draft[228:235, 188:205] = 55
        finished = m.finish(prior, draft, points, lambda a: a)
        np.testing.assert_array_equal(finished[:180], prior[:180])
        self.assertEqual(finished[232, 196, 0], 55)
        with self.assertRaises(ValueError):
            m.finish(prior, draft, points, lambda a: a[:50])