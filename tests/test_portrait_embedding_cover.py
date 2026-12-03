from itertools import combinations
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from portrait_embedding_cover import (best_facility_pair, certified_threshold_cover, embedding_cover,
                                      expand_representative_order,
                                      portrait_appearance_distances, portrait_match_preserving_graph,
                                      portrait_representative_graph, stratified_minimax_cover,
                                      weighted_embedding_cover, weighted_facility_cover, weighted_threshold_cover)


class EmbeddingCoverTest(unittest.TestCase):
    def test_expands_all_groups_without_dropping_members(self):
        membership = [1, 2, 0, 0, 0, 1, 2, 0]
        priority = [0., 0., .3, .1, 0., 0., 0., .1]
        np.testing.assert_array_equal(
            expand_representative_order([4, 0, 6], membership, preference=priority),
            [4, 0, 6, 3, 5, 1, 7, 2],
        )
        np.testing.assert_array_equal(expand_representative_order([2, 0, 1], [1, 2, 0]), [2, 0, 1])

    def test_rejects_missing_or_invalid_cover_assignments(self):
        with self.assertRaisesRegex(ValueError, "valid group"):
            expand_representative_order([0, 1], [0, 1, -1])
        with self.assertRaisesRegex(ValueError, "unique"):
            expand_representative_order([0, 0], [0, 1, 1])
        with self.assertRaisesRegex(ValueError, "finite preference"):
            expand_representative_order([0, 2], [0, 0, 1], preference=[0., np.nan, 1.])

    def test_distance_respects_both_appearance_and_eye_movement(self):
        points = np.zeros((3, 98, 2))
        points[1, 60:68, 0] = 3.
        embeddings = [[1., 0.], [1., 0.], [.92, np.sqrt(1. - .92**2)]]
        d = portrait_appearance_distances(points, embeddings)
        np.testing.assert_allclose(d, [[0., 1.5, 1.], [1.5, 0., 1.5], [1., 1.5, 0.]])
        with self.assertRaisesRegex(ValueError, "unit appearance"):
            portrait_appearance_distances(points, np.asarray(embeddings) / 2)

    def test_representative_graph_matches_dense_joint_distances_across_tiles(self):
        rng = np.random.default_rng(139)
        marks = rng.normal(size=(39, 98, 2))
        marks[17:32, 76:96, 1] += 2.5
        points = rng.normal(scale=.13, size=(39, 9))
        points[:, 0] += 1.
        points /= np.linalg.norm(points, axis=1, keepdims=True)
        expected = portrait_appearance_distances(marks, points) <= 1.
        actual = portrait_representative_graph(marks, points)
        self.assertTrue(expected[np.triu_indices(len(points),1)].any())
        self.assertTrue((~expected).any())
        np.testing.assert_array_equal(actual, expected)

    def test_representative_graph_enforces_inclusive_cosine_and_each_region_limit(self):
        marks = np.zeros((3, 98, 2))
        marks[1:, 0:33, 0] = 2.
        marks[2, 51:60, 0] = 2.1
        points = [[1., 0.], [0., 1.], [0., 1.]]
        np.testing.assert_array_equal(portrait_representative_graph(marks, points, minimum_cosine=0.),
                                      [[True, True, False], [True, True, False], [False, False, True]])
        np.testing.assert_array_equal(portrait_representative_graph(marks, points, minimum_cosine=0.,
                                                                    max_landmark_motion=[0., 0., 3., 0., 2.]),
                                      np.ones((3, 3), dtype=bool))
        with self.assertRaisesRegex(ValueError, "motion limit"):
            portrait_representative_graph(marks, points, max_landmark_motion=-1.)
        with self.assertRaisesRegex(ValueError, "motion limit"):
            portrait_representative_graph(marks, points, max_landmark_motion=[2., 2.])

    def test_match_preserving_graph_uses_angular_and_regional_slack(self):
        angles = np.array([0., .05, .05, .40])
        points = np.column_stack((np.cos(angles), np.sin(angles)))
        marks = np.zeros((4, 98, 2))
        marks[1, 60:68, 0] = .15
        marks[2, 60:68, 0] = .3
        match = [1., 1., 1., 1., 1.]
        source = [.8, 1., 1., 1., 1.]
        graph = portrait_match_preserving_graph(marks, points, match_cosine=.55, source_cosine=.65,
                                                match_motion=match, source_motion=source)
        np.testing.assert_array_equal(graph, [[True, True, False, False], [True, True, True, False],
                                               [False, True, True, False], [False, False, False, True]])
        boundary_angle = np.arccos(.65)
        for i, j in zip(*np.nonzero(graph), strict=True):
            for sign in (-1, 1):
                angle = angles[i] + sign * boundary_angle
                self.assertGreaterEqual(np.dot(points[j], [np.cos(angle), np.sin(angle)]), .55)
        with self.assertRaisesRegex(ValueError, "stronger source gate"):
            portrait_match_preserving_graph(marks, points, match_cosine=.55, source_cosine=.50,
                                            match_motion=match, source_motion=source)

    def test_match_preserving_graph_does_not_merge_a_tiny_nonzero_angle_at_zero_slack(self):
        points = [[1., 0.], [1., 1.e-200], [1., 0.], [1., 0.]]
        marks = np.zeros((4, 98, 2))
        marks[3, 67, 0] = 1.e-200
        graph = portrait_match_preserving_graph(marks, points, match_cosine=.55, source_cosine=.55,
                                                match_motion=2., source_motion=2.)
        np.testing.assert_array_equal(graph, [[True, False, True, False], [False, True, False, False],
                                               [True, False, True, False], [False, False, False, True]])

    def test_respects_budget_and_reports_true_nearest_distances(self):
        points = np.array([[1, 0], [-1, 0], [0, 1], [0, -1]], np.float32)
        selected, radii = embedding_cover(points, 3)
        self.assertEqual(selected, [0, 1, 2])
        self.assertEqual(len(radii), len(selected))
        distances = np.linalg.norm(points[:, None] - points[None, :], axis=2)
        for prefix, radius in enumerate(radii, 1):
            actual = distances[:, selected[:prefix]].min(axis=1).max()
            self.assertAlmostEqual(actual, radius, places=6)
            optimal = min(distances[:, centers].min(axis=1).max()
                          for centers in combinations(range(len(points)), prefix))
            self.assertGreaterEqual(radius + 1e-6, optimal)
            self.assertLessEqual(radius / 2 - 1e-6, optimal)

    def test_stops_at_target_radius_and_does_not_repeat_duplicates(self):
        points = [[1, 0], [0, 1], [1, 0], [0, 1]]
        self.assertEqual(embedding_cover(points, 9, start=2), ([2, 1], [np.sqrt(2), 0.]))
        self.assertEqual(embedding_cover(points, 4, start=1, radius=1.5), ([1], [np.sqrt(2)]))

    def test_extends_retained_centres_without_spending_budget_on_them(self):
        points = np.array([[1., 0.], [-1., 0.], [0., 1.], [0., -1.]])
        previous = np.array([[1., 0.], [.6, .8]])
        picked, radii = embedding_cover(points, 3, retained=previous)
        self.assertEqual(picked, [1, 3, 2])
        for count, actual in enumerate(radii, 1):
            centres = np.concatenate((previous, points[picked[:count]]))
            expected = np.linalg.norm(points[:, None] - centres[None, :], axis=2).min(axis=1).max()
            self.assertAlmostEqual(actual, expected)
        self.assertEqual(embedding_cover(points, 3, retained=points, radius=0.), ([], []))
        with self.assertRaisesRegex(ValueError, "retained unit-length"):
            embedding_cover(points, 3, retained=[[1., 0., 0.]])

    def test_rejects_empty_unnormalized_and_nonfinite_vectors(self):
        for points in ([], [[0., 0.]], [[1., 1.]], [[0., np.nan]]):
            with self.subTest(points=points), self.assertRaisesRegex(ValueError, "unit-length"):
                embedding_cover(points, 1)
        with self.assertRaisesRegex(ValueError, "starting index"):
            embedding_cover([[1., 0.]], 1, start=1)

    def test_stratified_cover_matches_exhaustive_allocations_and_ties(self):
        rng = np.random.default_rng(9137)
        labels = np.array([0, 1, 0, 2, 1, 2, 0, 1])
        for budget, minimum in ((5, 1), (6, 2), (8, 1)):
            for _ in range(8):
                distances = rng.integers(0, 12, (len(labels), len(labels)))
                np.fill_diagonal(distances, 0)
                oracle = []
                for selected in combinations(range(len(labels)), budget):
                    selected_labels = labels[list(selected)]
                    if min(np.bincount(selected_labels, minlength=3)) < minimum:
                        continue
                    rows = np.where(selected_labels[:, None] == labels, distances[list(selected)], np.inf)
                    nearest = rows.min(axis=0)
                    oracle.append((nearest.max(), nearest.mean(), selected))
                radius, mean, expected = min(oracle)
                self.assertEqual(stratified_minimax_cover(distances, labels, budget,
                                                          minimum_per_stratum=minimum),
                                 (expected, radius, mean))

    def test_stratified_cover_can_use_more_slots_for_the_more_dispersed_exposure(self):
        distances = np.zeros((8, 8))
        distances[:4, :4] = .5
        position = np.array([0, 1, 10, 30])
        distances[4:, 4:] = np.abs(position - position[:, None])
        np.fill_diagonal(distances, 0)
        strata = ["top"] * 4 + ["other"] * 4
        picked, radius, _ = stratified_minimax_cover(distances, strata, 4)
        self.assertEqual(picked, (0, 4, 6, 7))
        self.assertEqual(radius, 1)
        _, balanced, _ = stratified_minimax_cover(distances, strata, 4, minimum_per_stratum=2)
        self.assertEqual(balanced, 9)
        with self.assertRaisesRegex(ValueError, "budget"):
            stratified_minimax_cover(distances, strata, 3, minimum_per_stratum=2)

    def test_facility_cover_balances_weighted_modes_and_recomputes_utility(self):
        affinity = np.array([[1., 1., 0.], [0., 0., 1.], [.4, .4, .4]])
        weights = np.array([.25, .25, .50])
        selected, objectives = weighted_facility_cover(affinity, weights, 3)
        self.assertEqual(selected, [0, 1, 2])
        for i, utility in enumerate(objectives, 1):
            self.assertAlmostEqual(utility, affinity[selected[:i]].max(axis=0) @ weights)

    def test_facility_cover_preserves_prefix_and_does_not_divide_member_weights_by_count(self):
        affinity = np.array([[.9, .1], [0., .9], [.7, .5]])
        selected, objectives = weighted_facility_cover(affinity, [1., 5.], 2, initial=(0,))
        self.assertEqual(selected, [0, 1])
        np.testing.assert_allclose(objectives, [1.4/6., .9])
        with self.assertRaisesRegex(ValueError, "distinct"):
            weighted_facility_cover(affinity, [1., 5.], 2, initial=(0, 0))

    def test_facility_cover_counts_mirrored_rows_as_one_donor(self):
        affinity = [[1., 0.], [0., 1.], [.4, .8], [0., .3]]
        selected, utility = weighted_facility_cover(affinity, [1., 1.], 4, initial=(0,),
                                                     groups=[20, 20, 35, 47])
        self.assertEqual(selected, [0, 2, 3])
        np.testing.assert_allclose(utility, [.5, .9, .9])
        with self.assertRaises(ValueError):
            weighted_facility_cover(affinity, [1., 1.], 4, initial=(0, 1), groups=[20, 20, 35, 47])

    def test_threshold_cover_prefers_new_coverage_and_excludes_near_duplicates(self):
        distances = [[.7, 1.1, 2.8], [.4, .6, 1.8], [.1, 1.01, 1.01], [1.9, 1.5, .7]]
        conflicts = np.eye(4, dtype=bool)
        conflicts[1, 2] = conflicts[2, 1] = True
        weights = np.array([1., 3., 2.])
        selected, coverage = weighted_threshold_cover(distances, weights, 4, radius=1., conflicts=conflicts)
        self.assertEqual(selected, [0, 1, 3])
        np.testing.assert_allclose(coverage, [1./6., 4./6., 1.])
        matrix = np.asarray(distances)
        for count, reported in enumerate(coverage, 1):
            actual = (matrix[selected[:count]].min(axis=0) <= 1.) @ weights / weights.sum()
            self.assertAlmostEqual(actual, reported)

    def test_threshold_cover_breaks_ties_by_improvement_then_bank_order(self):
        distances = [[1., 3.], [1., 2.], [.8, 1.5], [.8, 1.5]]
        chosen, coverage = weighted_threshold_cover(distances, [1., 1.], 2, radius=1.,
                                                     conflicts=np.eye(4, dtype=bool))
        self.assertEqual(chosen, [0, 2])
        self.assertEqual(coverage, [.5, .5])

    def test_tiled_embedding_cover_matches_dense_cover_across_blocks(self):
        rng = np.random.default_rng(137)
        points = rng.normal(size=(291, 9))
        points /= np.linalg.norm(points, axis=1, keepdims=True)
        points[270] = points[0]
        weights = rng.random(len(points))
        distance = np.clip(1. - points @ points.T, 0., 2.)
        np.fill_diagonal(distance, 0.)
        for radius in (0., .12, .8, 2.):
            with self.subTest(radius=radius):
                conflicts = distance < radius
                np.fill_diagonal(conflicts, True)
                want, mass = weighted_threshold_cover(distance, weights, 8, radius=radius,
                                                      conflicts=conflicts, start=158)
                actual, objective = weighted_embedding_cover(points, weights, 8, radius=radius, start=158)
                self.assertEqual(actual, want)
                np.testing.assert_allclose(objective, mass)

    def test_tiled_embedding_cover_allows_two_points_at_the_radius_boundary(self):
        chosen, mass = weighted_embedding_cover([[1., 0.], [0., 1.]], [1., 1.], 3, radius=1.)
        self.assertEqual(chosen, [0, 1])
        self.assertEqual(mass, [1., 1.])

    def test_pair_search_recovers_best_joint_pair_when_greedy_is_suboptimal(self):
        affinity = np.array([[.6, .6, .6, .6], [1., 1., 0., 0.], [0., 0., 1., 1.]])
        greedy, scores = weighted_facility_cover(affinity, [1.] * 4, 2)
        self.assertEqual(greedy[0], 0)
        self.assertLess(scores[-1], 1.)
        self.assertEqual(best_facility_pair(affinity, [1.] * 4), ([1, 2], 1.))

    def test_threshold_certificates_bound_the_exhaustive_optimum(self):
        rng = np.random.default_rng(7741)
        for prefix in ((), (3, 1), tuple(range(7))):
            for _ in range(12):
                permitted = rng.random((7, 7)) < .28
                np.fill_diagonal(permitted, True)
                picked, witness = certified_threshold_cover(permitted, initial=prefix)
                expected = list(prefix)
                covered = permitted[expected].any(axis=0)
                while not covered.all():
                    index = int(np.argmax((permitted & ~covered).sum(axis=1)))
                    expected.append(index)
                    covered |= permitted[index]
                self.assertEqual(picked, expected)
                rest = [i for i in range(7) if i not in prefix]
                optimum = min(len(prefix) + len(more) for n in range(len(rest) + 1)
                              for more in combinations(rest, n)
                              if permitted[list(prefix + more)].any(axis=0).all())
                self.assertEqual(picked[:len(prefix)], list(prefix))
                self.assertEqual(len(picked), len(set(picked)))
                self.assertTrue(permitted[picked].any(axis=0).all())
                self.assertFalse(permitted[np.ix_(prefix, witness)].any())
                self.assertTrue((permitted[:, witness].sum(axis=1) <= 1).all())
                self.assertLessEqual(len(prefix) + len(witness), optimum)
                self.assertLessEqual(optimum, len(picked))

    def test_threshold_certificate_rejects_invalid_self_coverage(self):
        with self.assertRaisesRegex(ValueError, 'self-coverage'):
            certified_threshold_cover(np.zeros((2, 2), dtype=bool))
        cover = np.eye(4, dtype=bool)
        self.assertEqual(certified_threshold_cover(cover, initial=(2,)), ([2, 0, 1, 3], [0, 1, 3]))
        with self.assertRaisesRegex(ValueError, 'distinct'):
            certified_threshold_cover(cover, initial=(2, 2))


if __name__ == "__main__":
    unittest.main()
