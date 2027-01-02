import unittest
from unittest.mock import patch
import cv2
import numpy as np

from portrait_local_transfer_1223 import motion, line, restore, consensus, rank


class TransferTests(unittest.TestCase):
    def test_weak_signal(self):
        x = np.full((512,512,3), 130, 'u1')
        z, v = restore(x)
        self.assertEqual(v[2], 0.)
        np.testing.assert_array_equal(x, z)
        with self.assertRaises(ValueError):
            motion(x[1:])
        with self.assertRaises(ValueError):
            line(50,10)

    def test_motion(self):
        rng = np.random.default_rng(1223)
        x = rng.integers(0, 256, size=(512,512,3), dtype='u1')
        x = cv2.GaussianBlur(x, (5,5), 1.)
        k = line(4,21)
        self.assertAlmostEqual(float(k.sum()), 1., places=5)
        y = cv2.filter2D(x, -1, k)
        dx,dy,_ = motion(y)
        self.assertLess(np.hypot(dx-4,dy-21), 2.)
        self.assertGreaterEqual(consensus(y), 7)
        z,_ = restore(y)
        self.assertTrue(np.array_equal(y[0],z[0]))
        self.assertFalse(np.array_equal(y,z))

    def test_direction_never_overrides_appearance_gates(self):
        x = np.full((512,512,3), 130, 'u1')
        a = dict(clear=True, detector=.8, feature=.91, eye=.8, train=.8, raw_eye=.8,
                 raw_other=.8, match=.9, clarity=2., periodicity=.01, inner=[.8]*4)
        b = dict(a, feature=.8)
        r = dict(rows=[a,b],links=[])
        with patch('portrait_local_transfer_1223.score',side_effect=[.8,.9]*3):
            self.assertEqual(rank(x,[x,x],r)[0],[1])
            r['links'] = [(0,1)]
            self.assertEqual(rank(x,[x,x],r)[0],[0,1])
            b['clear'] = False
            self.assertEqual(rank(x,[x,x],r)[0],[0])