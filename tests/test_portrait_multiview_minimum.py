import unittest

import numpy as np

from portrait_multiview_minimum import minimum_worst_view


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


if __name__ == "__main__":
    unittest.main()
