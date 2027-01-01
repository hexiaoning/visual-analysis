import unittest

import numpy as np

from portrait_shape_veto_1043 import distance, filter_links, layout, threshold


class ShapeVeto(unittest.TestCase):
    def setUp(self):
        self.x = np.full((512, 512, 3), 120, dtype=np.uint8)
        self.y = self.x.copy()
        self.y[220:250, 150:350] = 20

    def test_flat_and_symmetric(self):
        a, b = layout(self.x), layout(self.y)
        self.assertEqual(distance(a, a), 0.)
        self.assertEqual(distance(a, b), distance(b, a))
        self.assertGreater(distance(a, b), .5)

    def test_only_removes_links(self):
        self.assertEqual(filter_links([self.x, self.y, self.x],
                                      [(0, 1), (0, 2)], .1), [(0, 1)])
        self.assertEqual(filter_links([self.x, self.y], [], 0), [])

    def test_invalid(self):
        with self.assertRaises(ValueError):
            layout(self.y.astype('f'))
        with self.assertRaises(ValueError):
            filter_links([self.x], [(0, 1)], .5)
        with self.assertRaises(ValueError):
            threshold([.2]*9)
        with self.assertRaises(ValueError):
            threshold([.2]*10+[np.nan])
        self.assertEqual(threshold([.2]*10+[.3]), .3)

    def test_screen_reselects_strongest_after_veto(self):
        from unittest.mock import patch
        from portrait_exposure_replay_1038 import screen
        with (patch('portrait_reference_gate_1031.resolved', return_value=True),
              patch('portrait_reference_gate_1031.features', return_value=None),
              patch('portrait_retain_anchor.distinct_views', return_value=lambda i, j: True),
              patch('portrait_aligned_novelty_1020.distinct', return_value=True),
              patch('portrait_echo_1008.fit', side_effect=[
                  dict(eye=.7, train=.7), dict(eye=.9, train=.9)]*2)):
            args = (self.x, [self.x, self.x.copy()], None, lambda x: .8)
            self.assertEqual(screen(*args)['ids'], [0, 1])
            self.assertEqual(screen(*args, shape_cutoff=.15)['ids'], [1])