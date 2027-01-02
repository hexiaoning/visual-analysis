import unittest

import numpy as np

from portrait_holdout_1199 import choose, detail_views


class Holdout(unittest.TestCase):
    @staticmethod
    def pick(*args, **kwargs):
        return choose(*args, alignment_score=.7, **kwargs)

    def test_uncertain_crop(self):
        for score in (.32, np.nan):
            self.assertEqual(choose(self.report, self.names, [1]*4, alignment_score=score), [])

    def setUp(self):
        self.row = dict(detector=.7, feature=.6, eye=.8, train=.8, raw_eye=.8,
                        raw_other=.8, match=.84, clarity=2., periodicity=.03,
                        inner=[.84]*4, clear=True)
        self.report = dict(rows=[self.row]*4, links=[(1, 2), (3, 1)])
        self.names = ['source', 'previous', 'local', 'decoder']

    def test_all_pairs(self):
        self.assertEqual(self.pick(self.report, self.names, [1]*4), [1, 2])
        self.report['links'].append((3, 2))
        self.assertEqual(self.pick(self.report, self.names, [1]*4), [1, 2, 3])
        self.assertFalse(self.pick(self.report, self.names, [1, 1, 1, .49]))
        self.assertFalse(self.pick(self.report, self.names, [1, 1, 1, np.nan]))

    def test_reject_and_limit(self):
        self.report['rows'][1] = dict(self.row, periodicity=.051)
        self.assertEqual(self.pick(self.report, self.names, [1]*4), [2])
        self.report['links'].append((2, 3))
        self.assertEqual(self.pick(self.report, ['source']+['decoder']*3, [1]*4), [2])

    def test_detail_preference(self):
        self.report['rows'][2] = dict(self.row, match=.94)
        self.report['rows'][3] = dict(self.row, match=.99)
        args = self.report, ['source']*2 + ['decoder']*2, [1]*4
        self.assertEqual(self.pick(*args), [2])
        self.assertEqual(self.pick(*args, prefer_detail=False), [3])
        self.report['rows'][2]['match'] = .8
        self.assertEqual(self.pick(*args), [3])

    def test_dc(self):
        raw = np.full((512, 512, 3), 90, np.uint8)
        bank = detail_views(raw, raw + 20)
        np.testing.assert_array_equal(bank[0], raw + 20)
        np.testing.assert_array_equal(bank[1:], np.stack([raw]*3))
        with self.assertRaises(ValueError):
            detail_views(raw[:10], raw)