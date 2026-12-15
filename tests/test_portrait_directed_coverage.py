import unittest

import numpy as np

from portrait_directed_coverage import directed_coverage


class DirectedCoverageTests(unittest.TestCase):
    def test_prevent_splicing_the_best_metrics_of_two_candidates(self):
        d = [[[0., 2.], [1.5, 0.]], [[0., 0.], [0., 0.]]]
        result = directed_coverage(d, np.ones((2, 2)))
        self.assertEqual(result['choices'], [1, 0])
        self.assertEqual(result['hits'], 1)
        self.assertFalse(result['covered'])
        self.assertEqual(result['worst'], 1.5)

    def test_independent_reference_tolerances_and_reuse(self):
        d = [[[6., 3.]], [[5., .1]]]
        result = directed_coverage(d, [[6., 5.], [10., 1.]])
        self.assertTrue(result['covered'])
        self.assertEqual(result['choices'], [0, 0])
        self.assertEqual(result['ratios'], [1., .5])

    def test_rejection_counts_as_miss(self):
        result = directed_coverage(np.empty((2, 0, 1)), [[1.], [1.]])
        self.assertFalse(result['covered'])
        self.assertEqual(result['hits'], 0)
        self.assertIsNone(result['worst'])

    def test_invalid_measurements(self):
        for d, limits in [([], []), ([[[-1.]]], [[1.]]), ([[[np.nan]]], [[1.]]),
                          ([[[1.]]], [[0.]]), ([[[1.]]], [1.])]:
            with self.assertRaises(ValueError):
                directed_coverage(d, limits)


if __name__ == '__main__':
    unittest.main()
