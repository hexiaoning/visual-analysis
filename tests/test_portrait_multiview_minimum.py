import unittest

import numpy as np

from portrait_multiview_minimum import minimum_worst_view, quantile_at_least


class WorstViewMinimumTests(unittest.TestCase):
    def test_minimum_matches_complete_scores_with_reordered_views(self):
        values = np.random.default_rng(141).integers(0, 100, size=(280, 15))
        result = minimum_worst_view(len(values), range(values.shape[1]),
                                    lambda row, view: values[row, view], (14, 91))
        self.assertEqual(result["best"]["score"], int(values.max(axis=1).min()))
        self.assertEqual(result["candidate_count"], sum(result[k] for k in
            ("fully_scored", "rejected_by_partial_score")))
        self.assertLess(sum(result["view_evaluations"].values()), values.size)

    def test_tie_keeps_first_known_winner_and_counts_every_candidate(self):
        result = minimum_worst_view(3, ("whole", "mouth"), lambda row, view: .18, (2,))
        self.assertEqual(result["best"]["index"], 2)
        self.assertEqual(result["best"]["views"], {"whole": .18, "mouth": .18})
        self.assertEqual(result["rejected_by_partial_score"], 2)

    def test_nonfinite_observation_is_invalid(self):
        with self.assertRaises(ArithmeticError):
            minimum_worst_view(1, ("one",), lambda row, view: float("nan"))

    def test_partial_samples_respect_interpolated_quantile(self):
        values = np.array([0, 0, 0, 1])
        self.assertFalse(quantile_at_least([values[-1:]], 4, .95, .9))
        self.assertTrue(quantile_at_least([values[-1:]], 4, 1., .9))
        self.assertTrue(quantile_at_least([[0.9], [1.]], 4, .95, .9))
        self.assertFalse(quantile_at_least([np.array([.5], dtype=np.float32)], 1, .95, .5+1.e-9))

    def test_exact_early_rejection_keeps_the_complete_winner(self):
        values = np.array([[.4, .2], [.5, .6], [.3, .2], [.3, .3]])
        calls = []

        def evaluate(index, view):
            calls.append((index, view))
            return values[index, view]

        def proof(index, view, cap):
            return quantile_at_least([[values[index, view]]], 1, .95, cap)

        result = minimum_worst_view(4, (0, 1), evaluate, can_reject=proof)
        self.assertEqual(result["best"], {"index": 2, "score": .3, "views": {0: .3, 1: .2}})
        self.assertEqual(calls, [(0, 0), (0, 1), (2, 0), (2, 1)])
        self.assertEqual(result["rejected_without_full_view"], 2)


if __name__ == "__main__":
    unittest.main()
