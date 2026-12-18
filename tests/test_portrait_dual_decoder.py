import unittest
import numpy as np
import portrait_dual_decoder as model
from portrait_preserve_candidates import expand


class DualDecoderTest(unittest.TestCase):
    def test_extension(self):
        adj = np.ones((10, 10), bool)
        np.fill_diagonal(adj, False)
        adj[2, 6] = adj[6, 2] = False
        graph = dict(old=[2, 4], diagnostics=[dict(eligible=i != 7) for i in range(10)],
                     edges=adj, distances=1.-np.eye(10))
        self.assertEqual(expand(graph, original_count=5), [2, 4, 5, 8, 9])
        for count in (0, 4, 10, 3.5):
            with self.assertRaises(ValueError):
                expand(graph, original_count=count)

    def test_group_size(self):
        with self.assertRaises(ValueError):
            model.select([None]*9, None)
