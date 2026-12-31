import unittest
import numpy as np

from portrait_pair_margin import pair_scores, objective


class PairMarginTests(unittest.TestCase):
    def test_winning_pair_is_shared_across_views(self):
        scores = np.tile(np.array([[.9, .7], [.7, .9]]*2)[:, None], (1, 1, 9, 1))
        _, _, margin = pair_scores(scores)
        self.assertAlmostEqual(margin, .2/3)
        scores[:, :, 1] = scores[:, :, 1, ::-1].copy()
        self.assertAlmostEqual(pair_scores(scores)[2], -.2)

    def test_matches_brute_force(self):
        from itertools import combinations, permutations
        rng = np.random.default_rng(876)
        scores = rng.random((2, 4, 9, 4))
        values = []
        for frame in scores:
            for u, v in combinations(frame, 2):
                values.append(max(.5*(u[:, p].min()+v[:, q].min()) +
                                  .5*min(.025, (u[:, p]-u[:, q]).min(),
                                         (v[:, q]-v[:, p]).min())
                                  for p, q in permutations(range(4), 2)))
        self.assertAlmostEqual(pair_scores(scores)[0], np.mean(values))

    def test_derivative(self):
        rng = np.random.default_rng(90)
        a = rng.normal(size=(2, 4, 25, 25))
        gram = a.swapaxes(-1, -2) @ a
        cross = rng.normal(size=(2, 4, 4, 9, 25))
        w = rng.normal(size=(4, 25, 5))
        _, grad, _ = objective(w, gram, cross)
        for _ in range(4):
            step = rng.normal(size=w.shape)
            hi, lo = [objective(w+s*step, gram, cross)[0] for s in (1.e-6, -1.e-6)]
            self.assertAlmostEqual((hi-lo)/2.e-6, (grad*step).sum(), places=7)

    def test_invalid(self):
        for x in [np.zeros((1, 4, 9, 1)), np.full((1, 4, 9, 2), np.nan)]:
            with self.assertRaises(ValueError):
                pair_scores(x)
