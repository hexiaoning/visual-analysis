import unittest
import numpy as np

import portrait_geometry_residuals as geometry
from portrait_strain_selection import shortlist


class TestBoundedSubstitution(unittest.TestCase):
    def setUp(self):
        # All candidates fall into one visual cluster. The choice is substitution.
        self.graph = dict(old=[0], edges=np.zeros((13, 13), bool),
                          distances=np.zeros((13, 13)),
                          diagnostics=[dict(eligible=i != 8) for i in range(13)])
        self.parents = np.tile(geometry.atlas.SCALES*5, (5, 1))
        self.model = geometry.calibrate(np.repeat(self.parents[None], 24, axis=0),
                                        np.tile(geometry.atlas.SCALES*5.6, (24, 1)))
        self.plans = [dict(motion=[0.]*6, actual=[6.5]*6) for _ in range(8)]
        self.plans[0] = dict(motion=[2.]*6, actual=[5.6]*6)
        self.plans[1]['actual'] = [5.65]*6
        self.plans[3]['actual'] = [5.6]*6

    def test_replaces_instead_of_duplicating(self):
        self.assertEqual(shortlist(self.graph, self.parents, self.plans, self.model), [6])
        self.assertEqual(shortlist(self.graph, self.parents, self.plans, self.model, equal=True), [6])
        self.assertEqual(self.graph['old'], [0])

    def test_invalid_measurements(self):
        self.plans[-1]['actual'][0] = np.nan
        with self.assertRaises(ValueError):
            shortlist(self.graph, self.parents, self.plans, self.model)
