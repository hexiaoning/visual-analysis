from unittest import TestCase

from portrait_finite_cover import cover


class FiniteCoverTest(TestCase):
    def test_assignments_are_direct_even_for_nontransitive_scores(self):
        matrix = [[0.0, 0.17, 0.23], [0.16, 0.0, 0.17], [0.23, 0.16, 0.0]]
        result = cover(3, 0, lambda rep, members: [matrix[src][rep] for src in members], 0.18)
        self.assertEqual(result.representatives, (0, 2))
        self.assertEqual(result.assignment, (0, 0, 2))
        self.assertEqual(result.scores, (0.0, 0.16, 0.0))

    def test_uses_source_to_representative_direction_and_inclusive_gate(self):
        matrix = [[0.0, 0.29, 0.18], [0.01, 0.0, 0.18], [0.01, 0.8, 0.0]]
        result = cover(3, 2, lambda rep, members: [matrix[src][rep] for src in members], 0.18)
        self.assertEqual(result.representatives, (2,))
        self.assertEqual(result.assignment, (2, 2, 2))
        self.assertEqual(result.scores, (0.18, 0.18, 0.0))

    def test_rejects_invalid_coverage_scores(self):
        self.assertRaises(ValueError, cover, 2, 0, lambda rep, members: [0.0], 0.18)
        self.assertRaises(ValueError, cover, 2, 0, lambda rep, members: [0.2, 0.0], 0.18)
        self.assertRaises(ValueError, cover, 1, 0, lambda rep, members: [float('nan')], 0.18)
