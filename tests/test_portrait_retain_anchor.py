import unittest

from portrait_retain_anchor import retain, choose_group


class RetainTests(unittest.TestCase):
    def test_pair_does_not_displace_anchor(self):
        self.assertEqual(retain([1]*3, [.7, .9, .8],
                                lambda i, j: set((i, j)) == {0, 2}), [1])

    def test_prefix_and_all_comparisons(self):
        def different(i, j):
            return {i, j} != {0, 3}
        for limit in (1, 2, 3, 4):
            self.assertEqual(retain([1, .5, 1, .8, .75], [.8, 1, .9, .8, .7],
                                    different, limit=limit), [2, 0, 4][:limit])

    def test_group_tolerance(self):
        groups = {'a': [.8], 'b': [.74, .96], 'c': [.78, .78]}
        self.assertEqual(choose_group(groups), 'c')
        self.assertEqual(choose_group(groups, .01), 'a')
        self.assertIsNone(choose_group({}))
        self.assertEqual(choose_group({'p': [.4, .5]}), 'p')

    def test_abstention(self):
        self.assertEqual(retain([.6], [1], None), [])
        for q in ([], [float('nan')], [-1]):
            with self.assertRaises(ValueError):
                retain([1], q, None)
        with self.assertRaises(ValueError):
            choose_group({'a': []})
