import unittest

import numpy as np
import portrait_appearance_coverage as coverage


class AppearanceCoverage(unittest.TestCase):
    def setUp(self):
        self.targets = {'a': [1, 2], 'b': [1, 2]}
        self.distance = {1: {'a': .1, 'b': .8}, 2: {'a': .9, 'b': .2}}
        self.pair = [('a', 'b')]

    def test_one_candidate_hits_both_but_does_not_cover_distinct_looks(self):
        result = coverage.assign({'a': [1], 'b': [1]}, self.distance, self.pair, [(1, 2)])
        self.assertEqual(len(result['independent']), 2)
        self.assertEqual(result['assignment'], {'a': 1})
        self.assertFalse(result['complete'])

    def test_shared_candidate_allowed_for_similar_references(self):
        result = coverage.assign({'a': [1], 'b': [1]}, self.distance, [], [])
        self.assertTrue(result['complete'])
        self.assertEqual(result['pair_count'], 0)

    def test_strict_reoptimizes_instead_of_dropping_shared_candidate(self):
        self.distance[1]['b'] = .01
        choices = {'a': [1, 2], 'b': [1]}
        old = coverage.assign(choices, self.distance, [], [(1, 2)])
        self.assertEqual(old['assignment'], {'a': 1, 'b': 1})
        strict = coverage.assign(choices, self.distance, [], [(1, 2)], one_to_one=True)
        self.assertEqual(strict['assignment'], {'a': 2, 'b': 1})
        self.assertEqual(strict['consistent'], 0)

    def test_strict_rejects_aliases_even_for_similar_references(self):
        for eligible, pairs in (({'a': [1], 'b': [1]}, [(1, 2)]), (self.targets, [])):
            result = coverage.assign(eligible, self.distance, [], pairs, one_to_one=True)
            self.assertEqual(len(result['assignment']), 1)
            self.assertEqual(len(result['independent']), 2)
            self.assertFalse(result['complete'])

    def test_strict_still_checks_preference_on_distinct_references(self):
        self.distance[2]['a'] = .01
        result = coverage.assign(self.targets, self.distance, self.pair, [(1, 2)], one_to_one=True)
        self.assertFalse(result['complete'])
        self.assertEqual(result['consistent'], 0)

    def test_strict_image_pipeline_does_not_reuse_an_output(self):
        pic = np.random.default_rng(10).integers(0, 255, (512, 512, 3), dtype=np.uint8)
        result = coverage.evaluate({'a': pic, 'b': pic.copy()}, {1: pic}, {'a': [1], 'b': [1]},
                                   one_to_one=True)
        self.assertEqual(len(result['assignment']), 1)
        self.assertEqual(result['consistent'], 0)

    def test_two_copies_cannot_serve_different_looks(self):
        result = coverage.assign(self.targets, self.distance, self.pair, [])
        self.assertFalse(result['complete'])

    def test_both_prefer_the_same_reference(self):
        self.distance[2]['a'] = .01
        result = coverage.assign(self.targets, self.distance, self.pair, [(1, 2)])
        self.assertFalse(result['complete'])

    def test_distinct_candidates_prefer_their_own_references(self):
        result = coverage.assign(self.targets, self.distance, [('b', 'a')], [(2, 1)])
        self.assertEqual(result['assignment'], {'a': 1, 'b': 2})
        self.assertEqual(result['consistent'], 1)
        self.assertTrue(result['complete'])

    def test_individually_possible_pairs_can_conflict(self):
        d = {1: {'a': 0., 'b': 2., 'c': 1.}, 2: {'a': 1., 'b': 0., 'c': 2.},
             3: {'a': 2., 'b': 1., 'c': 0.}, 4: {'a': 1., 'b': 0., 'c': 2.}}
        result = coverage.assign({'a': [1], 'b': [2, 4], 'c': [3]}, d,
                                 [('a', 'b'), ('b', 'c')], [(1, 2), (3, 4)])
        self.assertEqual(result['possible'], 2)
        self.assertEqual(result['consistent'], 1)
        self.assertFalse(result['complete'])

    def test_motion_bank_does_not_truncate_late_candidates(self):
        d = {i: {'a': .1, 'b': .9} for i in range(1, 8)}
        d[8] = {'a': .8, 'b': .2}
        result = coverage.assign({'a': [1], 'b': [1, 8]}, d, self.pair, [(1, 8)], one_to_one=True)
        self.assertEqual(result['assignment'], {'a': 1, 'b': 8})
        with self.assertRaises(ValueError):
            coverage.assign(self.targets, {**d, 9: d[8]}, self.pair, [(1, 2)])

    def test_no_prediction(self):
        result = coverage.assign({'a': [], 'b': []}, {}, self.pair, [])
        self.assertFalse(result['complete'])
        self.assertFalse(result['assignment'])

    def test_bad_data(self):
        with self.assertRaises(ValueError):
            coverage.assign(self.targets, {}, self.pair, [])
        self.distance[1]['a'] = np.nan
        with self.assertRaises(ValueError):
            coverage.assign(self.targets, self.distance, self.pair, [])

    def test_real_image_operations(self):
        a, b = np.random.default_rng(21).integers(0, 255, (2, 512, 512, 3), dtype=np.uint8)
        result = coverage.evaluate({'a': a, 'b': b}, {1: b.copy(), 2: a.copy()}, self.targets)
        self.assertTrue(result['complete'])
        self.assertEqual(result['consistent'], 1)
        self.assertEqual(result['assignment'], {'a': 2, 'b': 1})

    def test_largest_diverse_set_can_lose_a_match(self):
        d = {**self.distance, 3: {'a': .8, 'b': .9}}
        e = dict(distances=d, ref_pairs=self.pair, candidate_pairs=[(2, 3)])
        result = coverage.selection_bound({'a': [1], 'b': []}, e, [3, 1, 2], [(3, 2)])
        self.assertEqual(result['subsets'], 5)
        self.assertEqual(result['largest']['outputs'], [2, 3])
        self.assertEqual(result['largest']['assignment'], {})
        self.assertEqual(result['best']['assignment'], {'a': 1})

    def test_ceiling_respects_differences_and_budget(self):
        e = dict(distances=self.distance, ref_pairs=self.pair, candidate_pairs=[])
        bound = coverage.selection_bound(self.targets, e, [1, 2], [(1, 2)])
        self.assertEqual(len(bound['best']['assignment']), 1)
        e['candidate_pairs'] = [(2, 1)]
        bound = coverage.selection_bound(self.targets, e, [1, 2], [(1, 2)], limit=1)
        self.assertEqual(len(bound['largest']['assignment']), 1)
        self.assertTrue(coverage.selection_bound(self.targets, e, [1, 2], [(1, 2)])['best']['complete'])
        self.assertEqual(coverage.selection_bound(self.targets, e, [], [])['best']['outputs'], [])
        for ids, pairs in [([1], [(1, 2)]), ([1, 1], []), ([3], []), ([2], [(2, 2)])]:
            with self.assertRaises(ValueError):
                coverage.selection_bound(self.targets, e, ids, pairs)

    def test_extra_modes_require_opt_in_and_participate_in_joint_matching(self):
        d = {i: {'a': .3, 'b': .7} for i in range(1, 13)}
        d[12] = {'a': .9, 'b': .1}
        accepted = {'a': [1], 'b': [1, 12]}
        with self.assertRaises(ValueError):
            coverage.assign(accepted, d, self.pair, [(1, 12)])
        result = coverage.assign(accepted, d, self.pair, [(1, 12)], one_to_one=True, max_candidates=12)
        self.assertEqual(result['assignment'], {'a': 1, 'b': 12})
        with self.assertRaises(ValueError):
            coverage.assign(accepted, d, self.pair, [(1, 12)], max_candidates=13)


    def test_pair_loss_witnesses(self):
        def check(hits=None, distinct=True, eligible=(1, 2), allowed=True, selected=()):
            e = dict(distances=self.distance, ref_pairs=self.pair,
                     candidate_pairs=[(2, 1)] if distinct else [])
            return coverage.pair_losses(hits or self.targets, e, eligible,
                                        [(2, 1)] if allowed else [], selected)[0]
        self.assertEqual(check({'a': [], 'b': [2]})['stage'], 'missing')
        self.assertEqual(check({'a': [1], 'b': [1]})['stage'], 'shared')
        self.assertEqual(check({'a': [2], 'b': [1]})['stage'], 'preference')
        self.assertEqual(check(distinct=False)['stage'], 'duplicate')
        self.assertEqual(check(eligible=[1], allowed=False)['stage'], 'quality')
        self.assertEqual(check(allowed=False)['stage'], 'incompatible')
        self.assertEqual(check(selected=[2])['stage'], 'selection')
        self.assertEqual(check(selected=[2, 1]), dict(refs=['a', 'b'], stage='retained',
                                                       last_pairs=[(1, 2)]))
        with self.assertRaises(ValueError):
            check(allowed=False, selected=[1, 2])
        with self.assertRaises(ValueError):
            check(selected=[3])
