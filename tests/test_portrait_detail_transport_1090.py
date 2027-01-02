import unittest
import numpy as np
from portrait_detail_transport_1090 import motion, transport


class DetailTransport(unittest.TestCase):
    def test_horizontal_ramp(self):
        x = np.indices((80, 80), dtype='f')[1]*2
        dx, dy, residual = motion(x, np.full_like(x, 3.))
        self.assertAlmostEqual(float(dx[40, 40]), 6/4.25, places=4)
        self.assertAlmostEqual(float(dy[40, 40]), 0.)
        self.assertLess(float(residual[40, 40]), .2)

    def test_agreement_and_mask(self):
        a = np.random.default_rng(1).integers(0, 256, (9, 512, 512, 3), dtype='uint8')
        valid = np.ones((512, 512), 'f')
        valid[180:250] = 0
        np.testing.assert_array_equal(transport(a, valid)[:, 180:250], a[5:, 180:250])
        a[1:5] = a[1]
        np.testing.assert_array_equal(transport(a, valid), a[5:])
        with self.assertRaises(ValueError):
            transport(a[:8], valid)

    def test_joint_gain_required(self):
        from unittest.mock import patch
        from portrait_detail_transport_1090 import supported_pair
        pictures = np.zeros((13, 4, 4, 3), 'uint8')
        rows = [dict(eye=.8, train=.9, detector=.7, clear=True) for _ in pictures]
        s = dict(rows=rows, links=[(9, 12)])
        with patch("portrait_echo_1008.fit", return_value=dict(eye=.8, train=.9)):
            self.assertEqual(supported_pair(pictures[0], pictures, s)[0], [5])
        with patch("portrait_echo_1008.fit", return_value=dict(eye=.91, train=.93)):
            self.assertEqual(supported_pair(pictures[0], pictures, s)[0], [9, 12])
            rows[12]["clear"] = False
            self.assertEqual(supported_pair(pictures[0], pictures, s)[0], [5])