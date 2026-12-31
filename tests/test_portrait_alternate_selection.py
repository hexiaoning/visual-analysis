import unittest
from unittest.mock import Mock

from portrait_alternate_selection import select_alternates


class AlternateSelectionTests(unittest.TestCase):
    def test_preserve_group_order_on_ties(self):
        self.assertEqual(select_alternates([[1, 0]], [1, 1], [.2, .3], None), (1,))

    def test_reject_duplicate_and_reuse_checks(self):
        check = Mock(side_effect=lambda a, b: (a, b) != (0, 1))
        ids = select_alternates([[0, 4], [1], [2, 3]], [5, 5, 5, 4, 1], [0]*5, check)
        self.assertEqual(ids, (4, 1, 2))
        self.assertEqual(len(check.call_args_list), len(set(c.args for c in check.call_args_list)))

    def test_similarity_spread_can_break_a_close_tie(self):
        ids = select_alternates([[0], [1, 2]], [1, 1, .95], [1, .1, .99], lambda a, b: True)
        self.assertEqual(ids, (0, 2))

    def test_no_feasible_assignment(self):
        self.assertIsNone(select_alternates([[0], [0]], [1], [1], None))
        self.assertIsNone(select_alternates([[0], [1]], [1, 1], [1, 1], lambda a, b: False))

    def test_invalid_scores_and_groups(self):
        for groups in [[], [[]], [[-1]], [[1]]]:
            with self.assertRaises(ValueError):
                select_alternates(groups, [0], [0], None)
        with self.assertRaises(ValueError):
            select_alternates([[0]], [float('nan')], [0], None)
