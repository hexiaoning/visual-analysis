import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

from portrait_regional_retrieval import regional_replay_scores, regional_retrieval_priorities, select_regional_evidence


class RegionalPortraitRetrievalTest(unittest.TestCase):
    def test_translation_is_reported_in_observation_pixels(self):
        for side in (16, 32):
            with self.subTest(side=side):
                observed = np.full((side, side), 30., dtype=np.float32)
                observed[5:8, 6:8] = 190
                observed[10:12, 10:13] = 150
                moved = np.roll(observed, 1, axis=1)
                regions = np.full((2, side, side), .001, dtype=np.float32)
                regions[0, 4:9, 5:10] = 1
                regions[1, 9:13, 8:14] = 1
                scores, shifts = regional_replay_scores(observed, np.stack((observed, moved)), regions)
                np.testing.assert_array_equal(shifts[0], [[0, 0], [0, 0]])
                np.testing.assert_array_equal(shifts[1], [[-1, 0], [-1, 0]])
                np.testing.assert_allclose(scores[1], scores[0] - .035, atol=1e-6)

    def test_occluded_region_does_not_remove_the_separate_rankings(self):
        whole = np.array([.5, .5])
        local = np.array([[.9, .9, .3, .1], [.4, .2, .8, .9]])
        priorities = regional_retrieval_priorities(whole, local, [1., 1., .2, .1])
        np.testing.assert_array_equal(priorities.argmax(axis=0), [0, 0, 0, 1])
        with self.assertRaises(ValueError):
            regional_retrieval_priorities(whole, local, [0., 0., 0., 0.])

    def test_equal_support_routes_do_not_consume_duplicate_slots(self):
        priorities = [[1., 1., 1.], [.8, .6, .1], [.6, .8, .3], [.2, .4, .9]]
        selected = select_regional_evidence(priorities, 4)
        self.assertEqual(list(selected.items()), [(0, 0), (1, 0), (2, 1), (3, 2)])
