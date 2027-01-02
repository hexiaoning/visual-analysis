import unittest
import numpy as np
from portrait_motion_cover_1084 import paths
from portrait_temporal_split_1083 import select


class PathCover(unittest.TestCase):
    def test_diverse_with_cost_bound(self):
        lib = np.zeros((4, 32, 32, 2), 'f')
        lib[:2, 10:14, :, 0] = 2
        lib[2, 10:14, :, 1] = 12
        lib[3, 10:14, :, 1] = 23
        trace = [(.95, 0, 1.), (.951, 0, -1.), (.96, 1, -1.), (.96, 2, 1.), (1.1, 3, 1.)]
        self.assertEqual([x[1] for x in paths(lib, trace, 1.)], [0, 2])
        self.assertEqual(paths(lib, trace[:2], 1.)[1], (.95, 0, -1.))
        self.assertEqual(paths(lib, trace, .5)[0][1], -1)
        with self.assertRaises(ValueError):
            paths(lib, [], 1.)

    def test_trace_does_not_change_optimum(self):
        img = np.zeros((512, 512, 3), 'uint8')
        args = (img, img, np.ones((512, 512)), np.zeros((3, 32, 32, 2), 'f'),
                np.zeros((512, 512, 2), 'f'))
        trace = []
        a, x = select(*args)
        b, y = select(*args, trace=trace)
        self.assertEqual(len(trace), 6)
        self.assertEqual(x, y)
        np.testing.assert_array_equal(a, b)