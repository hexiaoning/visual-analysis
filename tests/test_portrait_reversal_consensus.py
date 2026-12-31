from itertools import product
import unittest

import numpy as np
from portrait_reversal_consensus import synchronize, reconcile, match_exposure


class ReversalTests(unittest.TestCase):
    def test_vote_matches_brute_force(self):
        rng = np.random.default_rng(877)
        for count in range(1, 9):
            x = rng.normal(size=(count, 40))
            z = x/np.linalg.norm(x, axis=1, keepdims=True)
            signs, q = synchronize(x)
            expected = max(np.linalg.norm(s @ z/count)**2
                           for s in np.array(list(product((-1, 1), repeat=count))))
            self.assertEqual(signs[0], 1)
            self.assertAlmostEqual(q, expected)
            self.assertAlmostEqual(q, np.linalg.norm(signs @ z/count)**2)

    def test_pair_reversal_and_exposure_invariance(self):
        rng = np.random.default_rng(82)
        a = rng.integers(0, 256, (7, 240, 240, 3), dtype=np.uint8)
        seq = np.stack([a, a[::-1], a[[0, 5, 2, 3, 4, 1, 6]]])
        aligned, local, signs, scores = reconcile(seq)
        np.testing.assert_array_equal(signs, [1, -1, 1])
        np.testing.assert_array_equal(local, a)
        self.assertTrue(np.allclose(scores[1:], 1.))
        for result in (aligned, local):
            np.testing.assert_allclose(result.mean(0), seq.mean((0, 1)), atol=3.e-5)

    def test_integer_integration_with_clipped_input(self):
        rng = np.random.default_rng(877)
        x = rng.integers(0, 256, (240, 240, 3), dtype=np.uint8)
        x[:3] = 0
        x[-3:] = 255
        f = rng.normal(127, 150, (7, 240, 240, 3))
        for gain in (0., 1., 1.6, 4.):
            result = match_exposure(x, f, gain)
            self.assertEqual(result.dtype, np.uint8)
            np.testing.assert_array_equal(result.sum(0), 7*x.astype('i'))
            np.testing.assert_array_equal(result[:, :3], 0)
            np.testing.assert_array_equal(result[:, -3:], 255)

    def test_no_motion_and_invalid(self):
        s, q = synchronize(np.zeros((8, 10)))
        self.assertEqual(q, 0)
        np.testing.assert_array_equal(s, 1)
        for x in (np.ones((0, 2)), np.ones((9, 2)), np.full((2, 3), np.nan)):
            with self.assertRaises(ValueError):
                synchronize(x)
        with self.assertRaises(ValueError):
            reconcile(np.zeros((1, 2, 240, 240, 3)))

    def test_saturated_increment_at_half_tie(self):
        x = np.full((512, 512, 3), 254, np.uint8)
        samples = np.array([250., 255., 255., 255., 255., 254., 251.])
        seq = np.broadcast_to(samples[:, None, None, None], (7, *x.shape))
        result = match_exposure(x, seq, 1.)
        np.testing.assert_array_equal(result.sum(0), 7*x.astype('i'))
        self.assertTrue(result.min() >= 250)
