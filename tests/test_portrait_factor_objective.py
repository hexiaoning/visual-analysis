from itertools import product
from unittest import TestCase

import numpy as np

from portrait_factor_objective import FactorObjective


class FactorObjectiveTest(TestCase):
    def test_joint_move_unlocks_a_single_coordinate_minimum(self):
        center = np.array([-1., 0.])
        groups = (np.array([[0., 0.], [2., 2.]]), np.array([[0., 0.], [-1., -2.]]))
        model = FactorObjective(groups)
        single, control = model.fit(center, (0, 0))
        both, trace = model.fit(center, (0, 0), [(1, 0)])
        self.assertEqual(single, (0, 0))
        self.assertEqual(control, [1.])
        self.assertEqual(both, (1, 1))
        self.assertEqual(trace, [1., 0.])

    def test_expanding_all_two_factor_moves_does_not_increase_energy(self):
        rng = np.random.default_rng(684)
        groups = tuple(rng.normal(size=(n, 8)) for n in (5, 4, 3))
        center = rng.normal(size=8)
        model = FactorObjective(groups)
        for first in product(range(5), range(4), range(3)):
            result, trace = model.fit(center, first, [(0, 1), (1, 2), (0, 2)], 20)
            self.assertTrue(all(after < before for before, after in zip(trace, trace[1:])))

            def score(address):
                error = center + sum(group[i] for group, i in zip(groups, address))
                return error @ error

            for axis, other in ((0, 1), (1, 2), (0, 2)):
                for x, y in product(range(len(groups[axis])), range(len(groups[other]))):
                    move = list(result)
                    move[axis], move[other] = x, y
                    self.assertLessEqual(score(result), score(move) + 1.e-9)
