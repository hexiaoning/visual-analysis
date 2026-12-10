from itertools import product
from unittest import TestCase

from portrait_appearance_gate import audit_gate


class AppearanceGateTest(TestCase):
    def test_exact_membership_and_minimum_match_full_matrix(self):
        values = (0.0, 0.1, 0.2, 0.4)
        for adjustment, gate in product(range(len(values)), values):
            rows = [(a, b, values[(i + adjustment) % len(values)])
                    for i, (a, b) in enumerate(product(values, repeat=2))]
            scores = [max(row) for row in rows]
            result = audit_gate((r[0] for r in rows), lambda i: iter(rows[i][1:]), gate)
            self.assertEqual(result.best_index, scores.index(min(scores)))
            self.assertEqual(result.best_score, min(scores))
            self.assertEqual(result.hits, tuple(i for i, score in enumerate(scores) if score <= gate))
            self.assertLessEqual(result.measured_views, 3 * len(rows))

    def test_rejects_at_the_first_proven_failed_view(self):
        def later(index):
            if index == 0:
                yield 0.2
                return
            if index == 1:
                yield 0.3
            raise RuntimeError("The remaining views were already immaterial")

        result = audit_gate([0.1, 0.15, 0.35], later, 0.2)
        self.assertEqual((result.best_index, result.hits, result.measured_views), (0, (0,), 5))

    def test_invalid_scores_are_refused(self):
        self.assertRaises(ValueError, audit_gate, [float("nan")], lambda _: (), 0.2)
        self.assertRaises(ValueError, audit_gate, [0.1], lambda _: (float("inf"),), 0.2)
