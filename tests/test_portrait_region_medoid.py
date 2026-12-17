import unittest
from unittest.mock import patch

import numpy as np

import portrait_motion_candidates as entry
import portrait_region_medoid as med


class RegionMedoidTests(unittest.TestCase):
    def test_independent_medoids_and_tail(self):
        coords = np.array([[1, 0, 3], [4, 2, 1], [2, 4, 3]], float)
        g = abs(coords[:, :, None]-coords[:, None, :])
        result = med.recipes(g)
        self.assertEqual(result[0], (0, 1, 2))
        self.assertEqual(len(set(result)), 5)
        self.assertEqual(med.recipes(g*0), [(0, 0, 0)])
        self.assertEqual(med.recipes(g, 1), result[:1])
        for wrong in [g[:2], -g, g+1, g*np.nan, np.zeros((3, 6, 6))]:
            with self.assertRaises(ValueError):
                med.recipes(wrong)

    def test_compose_transitions_preserve_the_three_regions(self):
        pics = [np.full((512, 512, 3), c, np.uint8) for c in (22, 94, 161)]
        mix = med.compose(pics, (0, 1, 2))
        self.assertEqual(mix.dtype, np.uint8)
        self.assertTrue(np.all(np.diff(mix[:, 256, 0].astype(int)) >= 0))
        self.assertEqual(list(mix[[240, 300, 365], 256, 0]), [22, 94, 161])
        self.assertTrue(np.array_equal(med.compose(pics, (2, 2, 2)), pics[2]))
        self.assertTrue(np.isfinite(med.distances(pics)).all())

    def test_projection_and_parent_budget(self):
        baseline = np.full((512, 512, 3), 120, np.uint8)
        pattern = baseline.copy()
        pattern[0::2] = 72
        pattern[1::2] = 168
        for side in (16, 32):
            raw = baseline[:side, :side]
            with patch.object(med, 'recipes', return_value=[(1, 0, 1)]):
                (pic, cost, parents), = med.alternatives(raw, baseline, 4., [(pattern, 3.)])
                self.assertTrue(med.joint.BlockMeanCamera(512//side).contains(raw, pic))
                self.assertGreaterEqual(cost, 4.)
                self.assertLessEqual(cost**2, 32.)
                self.assertEqual(parents, (1, 0, 1))
            actual = list(med.alternatives(raw, baseline, 1., [(pattern, 2.)]))
            self.assertEqual([parents for _, _, parents in actual], [(0, 0, 0)])
            with self.assertRaises(ValueError):
                list(med.alternatives(raw, baseline, 1., [(pattern+1, 1.)]))

    def test_distinct_and_replacement(self):
        pool = [(None, error) for error in [4., 2., 1., 3.]]
        with patch.object(med.patterns, 'supplement', return_value=lambda a, b: a//2 != b//2):
            self.assertEqual(med.select(pool, keep_center=True), [0, 2])
            self.assertEqual(med.select(pool, keep_center=False), [1, 2])
        self.assertEqual(med.select(pool[:1], keep_center=False), [0])

    def test_cli_path_does_not_expose_drafts(self):
        base = np.full((512, 512, 3), 120, np.uint8)
        raw = base[:16, :16]
        with patch('portrait_expression_modes.render', return_value=[(base+5, .5, base.copy(), 1.)]):
            results = entry._generate(raw, base, 2., None, None, None, 'medoid', False)
        self.assertEqual(len(results), 1)
        self.assertTrue(np.array_equal(results[0][1], base))
