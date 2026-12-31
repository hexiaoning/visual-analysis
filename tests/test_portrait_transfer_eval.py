import unittest
import numpy as np
from portrait_transfer_eval import evaluate


class TransferTest(unittest.TestCase):
    def setUp(self):
        x = np.zeros((9, 4, 2))
        x[:, 0] = [.9, .2]
        x[:, 1] = [.1, .8]
        self.data = dict(g=x, s=x, scores=np.ones((3, 2, 4)), energy=np.ones((3, 2, 4)))

    def score(self, ids, distinct=True):
        return evaluate(self.data, ids, [(0, 1)], lambda a, b: distinct)

    def test_reference_cannot_choose(self):
        r = self.score([0])
        self.assertEqual(r['picked'], [True, False, False, False])
        self.assertEqual((r['eligible'], r['dual']), (1, 0))
        self.assertEqual(self.score([])['picked'], [False]*4)
        self.assertEqual(self.score([0, 1])['dual'], 1)
        self.assertEqual(self.score([0, 1], False)['dual'], 0)

    def test_one_offset_or_band_vetoes(self):
        self.data['g'][8, 0, 0] = .54
        self.data['scores'][0, 1, 1] = .19
        r = self.score([0, 1])
        self.assertFalse(any(r['upper']))
        self.assertEqual(r['dual'], 0)

    def test_invalid(self):
        for indices in ([1, 1], [-1], [2]):
            with self.assertRaises(ValueError):
                self.score(indices)
