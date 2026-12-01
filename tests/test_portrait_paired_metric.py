import unittest

import numpy as np

from portrait_paired_metric import fit_paired_projection, paired_codes


class PairedMetricTests(unittest.TestCase):
    def test_paired_projection_aligns_unseen_pairs_in_different_coordinates(self):
        rng = np.random.default_rng(673)
        latent = rng.standard_normal((340, 5))
        different_blur = latent @ rng.standard_normal((5, 9)) + np.arange(9)
        different_clear = latent @ rng.standard_normal((5, 7)) - 7.
        x, a, y, b, correlations = fit_paired_projection(different_blur[:280], different_clear[:280],
                                                        penalty=.015, dimensions=5)
        blur_codes = paired_codes(different_blur[280:], x, a)
        clear_codes = paired_codes(different_clear[280:], y, b)
        score = blur_codes @ clear_codes.T
        self.assertGreaterEqual(int((score.argmax(axis=1) == np.arange(60)).sum()), 59)
        self.assertTrue(np.all(correlations[:-1] >= correlations[1:]))
        np.testing.assert_allclose(np.linalg.norm(blur_codes, axis=1), 1., atol=1.e-6)

    def test_constant_features_do_not_fabricate_similarity(self):
        left = np.ones((6, 5))
        right = np.ones((6, 3))*2
        x, a, y, b, correlations = fit_paired_projection(left, right, penalty=.1, dimensions=2)
        np.testing.assert_array_equal(paired_codes(left, x, a), np.zeros((6, 2)))
        np.testing.assert_array_equal(paired_codes(right, y, b), np.zeros((6, 2)))
        np.testing.assert_array_equal(correlations, np.zeros(2))

    def test_pair_count_and_output_rank_are_checked(self):
        with self.assertRaises(ValueError):
            fit_paired_projection(np.ones((3, 3)), np.ones((4, 3)), penalty=.1, dimensions=3)
        with self.assertRaises(ValueError):
            fit_paired_projection(np.ones((3, 3)), np.ones((3, 2)), penalty=.1, dimensions=3)
