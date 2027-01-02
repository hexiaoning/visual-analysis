import unittest
from portrait_alignment_selection_1138 import choose_aligned


class AlignmentSelection(unittest.TestCase):
    def setUp(self):
        self.rows = [dict(clear=True, detector=.8, eye=.97, train=.97) for _ in range(7)]
        self.report = dict(rows=self.rows, links=[])

    def test_tie_only(self):
        self.assertEqual(choose_aligned(self.report), [1])
        self.rows[1]['eye'] = .88
        self.assertEqual(choose_aligned(self.report), [0])

    def test_exclusion(self):
        self.rows[1]['detector'] = float('nan')
        self.assertEqual(choose_aligned(self.report), [0])
        for row in self.rows:
            row['clear'] = False
        self.assertEqual(choose_aligned(self.report), [])

    def test_preserve_distinct_count(self):
        self.report['links'] = [(0, 3)]
        self.assertEqual(choose_aligned(self.report), [0, 3])
        self.report['links'].append((1, 3))
        self.assertEqual(choose_aligned(self.report), [1, 3])