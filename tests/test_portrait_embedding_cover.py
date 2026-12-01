from itertools import combinations
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from portrait_embedding_cover import embedding_cover


class EmbeddingCoverTest(unittest.TestCase):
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

    def test_rejects_empty_unnormalized_and_nonfinite_vectors(self):
        for points in ([], [[0., 0.]], [[1., 1.]], [[0., np.nan]]):
            with self.subTest(points=points), self.assertRaisesRegex(ValueError, "unit-length"):
                embedding_cover(points, 1)
        with self.assertRaisesRegex(ValueError, "starting index"):
            embedding_cover([[1., 0.]], 1, start=1)


if __name__ == "__main__":
    unittest.main()
