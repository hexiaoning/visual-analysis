import unittest

import numpy as np

from portrait_exposure_projection import project, centrality, regions, anchored


class ProjectionTest(unittest.TestCase):
    def test_shared_correction_and_reversal(self):
        raw = np.full((512, 512, 3), 100, 'uint8')
        inputs = [raw+i for i in (5, 10, 20, 25)]
        bank = project(raw, inputs)
        np.testing.assert_array_equal(bank, np.array(inputs)-15)
        np.testing.assert_array_equal(bank[::-1], project(raw, inputs[::-1]))
        with self.assertRaises(ValueError):
            project(raw, inputs, -1.)

    def test_saturation(self):
        raw = np.full((512, 512, 3), 220, 'uint8')
        bank = project(raw, [np.zeros_like(raw), raw, raw, raw])
        self.assertEqual(bank.max(), 255)
        self.assertGreater(bank.min(), 36)

    def test_most_representative(self):
        vectors = np.zeros((5, 4, 2), 'f')
        vectors[:, :, 0] = 1
        vectors[1, 2] = [0, 1]
        score = centrality(vectors, [0, 1, 2, 3, 4])
        self.assertGreater(score[0], score[1])
        np.testing.assert_allclose(centrality(vectors, []), 0.)
        with self.assertRaises(ValueError):
            centrality(vectors, [5])

    def test_regions(self):
        p = np.random.default_rng(861).integers(0, 256, (512, 512, 3), dtype='uint8')
        a = regions([p]*5)
        np.testing.assert_allclose(centrality(a, [0, 1]), 1., atol=1.e-5)

    def test_best_must_survive(self):
        rank = [.99, .81, .78]
        self.assertEqual(anchored(rank, [0, 1, 2], {(1, 2): 4.}), (0,))
        self.assertEqual(anchored(rank, [0, 1, 2], {(0, 2): 4.}), (0, 2))
        self.assertFalse(anchored(rank, [0], {}, .45))
        self.assertFalse(anchored(rank, [], {}))
        with self.assertRaises(ValueError):
            anchored(rank, [0], {(0, 1): 4.})
