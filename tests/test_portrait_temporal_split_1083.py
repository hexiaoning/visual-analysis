import unittest
import numpy as np
from portrait_temporal_split_1083 import expand, select, warp


class TemporalSplit(unittest.TestCase):
    def test_zero_and_invalid(self):
        image = np.full((512, 512, 3), 128, 'uint8')
        support = np.ones((512, 512), 'f')
        library = np.ones((1, 32, 32, 2), 'f')
        span = np.zeros((512, 512, 2))
        flow, report = select(image, image, support, library, span)
        self.assertEqual(report['index'], -1)
        self.assertFalse(flow.any())
        with self.assertRaises(ValueError):
            select(image, image, support*0, library, span)
        library[0, 1, 1] = np.nan
        with self.assertRaises(ValueError):
            select(image, image, support, library, span)

    def test_controlled_blur(self):
        z = np.zeros((512, 512, 3), 'uint8')
        z[:, 256:] = 255
        lib = np.zeros((2, 32, 32, 2), 'f')
        lib[1, ..., 0] = 20
        f = expand(lib[1], 512)
        y = np.mean([warp(z, f, t) for t in np.linspace(-.5, .5, 7)], axis=0)
        _, fit = select(y.astype('uint8'), z, np.ones(z.shape[:2]), lib, f*0)
        self.assertEqual(fit['index'], 1)
        self.assertLess(fit['fitted'], fit['base'])

    def test_bounded(self):
        f = expand(np.full((32, 32, 2), 200., 'f'), 512)
        self.assertLessEqual(np.linalg.norm(f, axis=2).max(), 24.001)
        self.assertFalse(f[:50].any())

    def test_matched_strength(self):
        from portrait_temporal_split_1083 import choose_endpoints
        rows = [dict(clear=True, eye=.9, train=.9, detector=.8) for _ in range(9)]
        screen = dict(rows=rows, links=[[3, 8]])
        self.assertEqual(choose_endpoints(screen), [0])
        screen["links"].append([3, 6])
        self.assertEqual(choose_endpoints(screen), [3, 6])
        rows[6]["clear"] = False
        self.assertEqual(choose_endpoints(screen), [0])
        for r in rows:
            r["clear"] = False
        self.assertEqual(choose_endpoints(screen), [])