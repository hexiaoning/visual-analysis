import unittest
import numpy as np
from portrait_rank_transfer_1087 import rank, evidence


class Transfer(unittest.TestCase):
    def test_preserves_eligibility_and_distinctness(self):
        rows = [dict(eye=.94, train=.96, detector=.8, clear=True) for _ in range(4)]
        rows[2]['clear'] = False
        rows[3]['detector'] = .2
        group = dict(rows=rows, links=[])
        self.assertEqual(rank(group, [.4, .42, .95, .95]), [1])
        group['links'] = [(0, 1)]
        self.assertEqual(rank(group, [.4, .42, .95, .95]), [0, 1])
        with self.assertRaises(ValueError):
            rank(group, [np.nan]*4)

    def test_limited_adjustment(self):
        rows = [dict(eye=v, train=.95, detector=.8, clear=True) for v in (.96, .9)]
        self.assertEqual(rank(dict(rows=rows, links=[]), [0., 1.]), [0])

    def test_mirrored_alignment(self):
        a = np.full((112, 112, 3), (255, 0, 0), 'uint8')
        b = a[..., ::-1].copy()
        matrix = np.eye(2, 3, dtype='f')
        def encode(t):
            return t.mean((2, 3))
        scores = evidence(a, [a, b], matrix, encode)
        self.assertAlmostEqual(scores[0], 1., places=5)
        self.assertLess(scores[1], 0.)
        np.testing.assert_array_equal(matrix, np.eye(2, 3))
        with self.assertRaises(ValueError):
            evidence(a, [b], matrix, lambda t: np.zeros(4))