import unittest

from portrait_bank_ceiling import consistent_coverage


class BankCeilingTests(unittest.TestCase):
    def test_views_must_agree_on_assignment_and_preference(self):
        g = [[.9, .8], [.7, .95]]
        swapped = [row[::-1] for row in g]
        for view in (g, swapped):
            self.assertEqual(consistent_coverage(view, view, [(0, 1)])["pairs"], [(0, 1)])
        both = [g, swapped]
        self.assertEqual(consistent_coverage(both, both, [(0, 1)])["pairs"], [])
        self.assertEqual(consistent_coverage([g, g], both, [(0, 1)])["pairs"], [])
        self.assertEqual(consistent_coverage(g, g, [(0, 1)], margin=.11)["pairs"], [])
        self.assertEqual(consistent_coverage([g, g], [g, g], [(0, 1)], margin=.09)["pairs"], [(0, 1)])

    def test_no_cross_view_substitution_at_threshold(self):
        g = [[[.9, .54]], [[.54, .9]]]
        self.assertEqual(consistent_coverage(g, g, [])["individual"], 0)
        for margin in (-1, float("nan")):
            with self.assertRaises(ValueError):
                consistent_coverage(g, g, [], margin=margin)

    def test_independent_pair_witnesses_can_conflict(self):
        # Reference zero needs candidate A against one and B against two.
        g = [[.9, .8, .85, .7], [.6, .6, .95, .3], [.9, .4, .3, .85]]
        s = [[.8, .8, .7, .7], [.5, .5, .8, .2], [.5, .5, .2, .9]]
        result = consistent_coverage(g, s, [(0, 1), (0, 2)])
        self.assertEqual(result["individual"], 3)
        self.assertEqual(len(result["pairs"]), 2)
        self.assertEqual(len(result["assignment"]), 2)

    def test_alternate_cannot_occupy_same_slot(self):
        g = [[.9, .6], [.6, .9]]
        self.assertEqual(len(consistent_coverage(g, g, [(1, 0)])["assignment"]), 2)
        single = consistent_coverage(g, g, [(1, 0)], slots=[0, 0])
        self.assertEqual(len(single["assignment"]), 1)
        self.assertEqual(single["pairs"], [])

    def test_similar_references_can_share_at_threshold(self):
        result = consistent_coverage([[.55], [.55]], [[.4], [.4]], [])
        self.assertEqual(result["assignment"], {0: 0, 1: 0})

    def test_tie_and_empty_bank(self):
        g = [[.8, .8], [.7, .9]]
        self.assertEqual(consistent_coverage(g, g, [(0, 1)])["pairs"], [])
        self.assertEqual(consistent_coverage([[]], [[]], [])["assignment"], {})

    def test_invalid_measurements(self):
        for g, s, pairs in [([[float("nan")]], [[1]], []), ([[1]], [[]], []),
                            ([[1]], [[1]], [(0, 0)]), ([[1]], [[1]], [(0, 1)])]:
            with self.assertRaises(ValueError):
                consistent_coverage(g, s, pairs)

    def test_matches_exhaustive_search_on_small_banks(self):
        from itertools import combinations, product
        import numpy as np

        def allowed(ids):
            used = set(ids) - {-1}
            if len({slots[j] for j in used}) != len(used):
                return False
            for i, j in pairs:
                p, q = ids[i], ids[j]
                if min(p, q) < 0:
                    continue
                if min(g[i, p]-g[i, q], g[j, q]-g[j, p],
                       s[i, p]-s[i, q], s[j, q]-s[j, p]) <= 0:
                    return False
            return True

        rng = np.random.default_rng(826)
        for _ in range(300):
            n = int(rng.integers(1, 8))
            g, s = [rng.integers(3, 10, size=(4, n))/10 for _ in range(2)]
            pairs = [p for p in combinations(range(4), 2) if rng.random() < .7]
            slots = rng.integers(0, 5, size=n)
            choices = [[-1]+np.flatnonzero(row).tolist() for row in (g >= .55) & (s >= .4)]
            expected = max(sum(p >= 0 for p in ids) for ids in product(*choices) if allowed(ids))
            result = consistent_coverage(g, s, pairs, slots=slots)
            self.assertEqual(len(result["assignment"]), expected)
            witness = [result["assignment"].get(i, -1) for i in range(4)]
            self.assertTrue(allowed(witness))
            self.assertTrue(all(i in row for i, row in zip(witness, choices)))
