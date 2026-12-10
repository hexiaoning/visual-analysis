from unittest import TestCase

import numpy as np

from portrait_observation_modes import joint_observation_modes


class JointObservationModeTest(TestCase):
    def test_visible_combination_cancels_measured_change(self):
        sources = np.eye(3)
        visible = np.array([[2., 0.], [-2., 0.], [0., 1.]])
        camera = np.array([[1.], [1.], [0.]])
        modes, ratios = joint_observation_modes(sources, visible, camera, ridge=.1, limit=3)
        self.assertGreater(ratios[0], ratios[1])
        self.assertAlmostEqual(float((modes[0] @ camera)[0]), 0., places=7)
        self.assertGreater(np.linalg.norm(modes[0] @ visible), np.linalg.norm(modes[1] @ visible))

    def test_rank_deficient_basis_still_has_finite_solution(self):
        duplicates = np.ones((4, 3))
        modes, ratios = joint_observation_modes(duplicates, duplicates, duplicates, ridge=.1, limit=2)
        self.assertEqual(modes.shape, (2, 4))
        self.assertTrue(np.isfinite(modes).all())
        self.assertEqual(ratios.shape, (2,))
