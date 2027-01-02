import unittest
import numpy as np

from portrait_patch_posterior_1142 import disagreement, patches, select
from portrait_preimage import BlockMeanCamera


class PatchPosteriorTests(unittest.TestCase):
    def setUp(self):
        r = np.random.default_rng(1142)
        self.x, self.y = r.integers(0, 256, (2, 512, 512, 3), dtype=np.uint8)
        self.cam = BlockMeanCamera(16)
        self.obs = self.cam.forward(self.x)
        self.y = self.cam.project_smooth(self.obs, self.y)
        self.row = dict(clear=True, eye=.9, train=.9, detector=.8)

    def test_translation_symmetry_and_structure(self):
        a, b = patches(self.x), patches(self.y)
        self.assertGreater(disagreement(a, b), .30)
        self.assertEqual(disagreement(a, b), disagreement(b, a))
        self.assertLess(disagreement(a, patches(np.roll(self.x, 2, axis=1))), .01)
        self.assertLess(disagreement(a, a), 1.e-5)

    def test_extra_edges_cannot_bypass_quality(self):
        report = dict(rows=[self.row, self.row], links=[])
        self.assertEqual(select(self.obs, [self.x, self.y], report)['ids'], [0, 1])
        self.assertEqual(len(select(self.obs, [self.x, self.x], report)['ids']), 1)
        for change in (dict(clear=False), dict(detector=.1), dict(eye=float('nan'))):
            report['rows'][1] = dict(self.row, **change)
            self.assertEqual(select(self.obs, [self.x, self.y], report)['ids'], [0])

    def test_bad_replay_and_format(self):
        with self.assertRaises(ValueError):
            select(self.obs, [np.zeros_like(self.x)], dict(rows=[self.row], links=[]))
        with self.assertRaises(ValueError):
            patches(self.x.astype(float))
        with self.assertRaises(ValueError):
            disagreement(np.zeros(3), np.zeros(3))