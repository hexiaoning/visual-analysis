import unittest
import cv2
import numpy as np

from portrait_conditional_detail_1224 import transfer, select


def row(**kwargs):
    result = dict(match=.88, detector=.8, feature=.8, eye=.82, train=.82, raw_eye=.82,
                  raw_other=.82, clarity=2., periodicity=.01, inner=[.8]*4, clear=True)
    result.update(kwargs)
    return result


class ConditionalDetailTests(unittest.TestCase):
    def test_constant_and_invalid(self):
        flat = np.full((512, 512, 3), 100, 'u1')
        np.testing.assert_array_equal(transfer(flat, flat), flat)
        with self.assertRaises(ValueError):
            transfer(flat, flat[1:])

    def test_reproducibility(self):
        rng = np.random.default_rng(22)
        x = rng.integers(0, 256, (512, 512, 3), dtype='u1')
        a = cv2.GaussianBlur(x, (9, 9), 1.3)
        z = transfer(a, x)
        self.assertEqual(z.dtype, x.dtype)
        self.assertFalse(np.array_equal(z, x))
        self.assertFalse(np.array_equal(z, a))
        np.testing.assert_array_equal(z, transfer(a, x))

    def test_switch_only_compatible_candidate(self):
        rows = [row(), row(), row(feature=.7)]
        self.assertEqual(select(rows, [(0,1),(0,2)], [.86,.91,.96]), [0,2])
        self.assertEqual(select(rows, [(0,1)], [.86,.91,.96]), [0,1])
        rows[2]['clear'] = False
        self.assertEqual(select(rows, [(0,1),(0,2)], [.86,.91,.96]), [0,1])
        with self.assertRaises(ValueError):
            select(rows, [], [.9, .8, np.nan])