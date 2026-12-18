import unittest

import cv2
import numpy as np

import portrait_local_eigenmodes as bands
from portrait_preimage import BlockMeanCamera


class LocalEigenmodesTest(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(702)
        self.bank = rng.integers(0, 256, (32, 128, 128), dtype=np.uint8)
        self.raw = rng.integers(50, 200, (32, 32, 3), dtype=np.uint8)
        self.guide = cv2.resize(self.raw, (512, 512), interpolation=cv2.INTER_NEAREST)

    def test_flat_bank_has_no_variation(self):
        signals, mask = bands.innovations(self.raw, np.zeros_like(self.bank))
        self.assertEqual(signals.shape, (3, 128, 128))
        self.assertFalse(np.any(signals))
        self.assertGreater(mask.sum(), 0)
        self.assertLessEqual(mask.max(), 1.)

    def test_duplicate_phases_do_not_consume_neighbor_budget(self):
        # A constant offset identifies each training row even after shifting.
        training = np.arange(32, dtype=np.uint8)[:, None, None]+np.zeros_like(self.bank)
        for box in bands.REGIONS:
            patches, _, _ = bands._neighbors(training, bands._luma(self.raw), box, 16)
            self.assertEqual(len(np.unique(patches[:, 0, 0])), 16)

    def test_replay_and_border(self):
        baseline = self.guide.copy()
        signals, _ = bands.innovations(self.raw, self.bank)
        self.assertTrue(np.isfinite(signals).all())
        self.assertGreater(np.linalg.norm(signals[1:]), 0.)
        proposals = list(bands.guides(self.raw, baseline, self.bank))
        self.assertEqual(len(set(q.tobytes() for q in proposals)), 4)
        outside = np.ones((512, 512), bool)
        outside[128:416, 128:384] = False
        for q in proposals:
            self.assertTrue(BlockMeanCamera(16).contains(self.raw, q))
            self.assertTrue(np.array_equal(baseline[outside], q[outside]))
        self.assertTrue(np.array_equal(baseline, self.guide))

    def test_reject_unregistered_or_invalid(self):
        with self.assertRaises(ValueError):
            list(bands.guides(self.raw ^ 1, self.guide, self.bank))
        with self.assertRaises(ValueError):
            bands.innovations(self.raw, self.bank[:4])
        with self.assertRaises(ValueError):
            bands.innovations(self.raw[:, :30], self.bank)
        with self.assertRaises(ValueError):
            bands.innovations(self.raw, self.bank.astype(float))

    def test_distinguish_phase_from_correct_mean(self):
        base = np.full_like(self.guide, 128)
        moved = base.copy()
        moved[208:272, 160:320:16] = 255
        moved[208:272, 175:320:16] = 1
        self.assertEqual(bands.assess(base, base), (0., 0.))
        stress, clip = bands.assess(base, moved)
        self.assertGreater(stress, 0.)
        self.assertGreater(clip, .02)
        with self.assertRaises(ValueError):
            bands.assess(base, base ^ 1)

    def test_high_recall_exhaustive_graphs(self):
        from itertools import combinations
        pairs = list(combinations(range(5), 2))
        for mask in range(1 << len(pairs)):
            edges = np.zeros((5, 5), bool)
            for bit, (a, b) in enumerate(pairs):
                edges[a, b] = edges[b, a] = bool(mask & (1 << bit))
            permitted = [True]*5
            got = bands.largest_compatible(permitted, edges)
            feasible = []
            for group in range(1, 32, 2):
                members = [i for i in range(5) if group & (1 << i)]
                if all(edges[i, j] for i, j in combinations(members, 2)):
                    feasible.append(members)
            self.assertIn(got, feasible)
            self.assertEqual(len(got), max(map(len, feasible)))

    def test_quality_exclusions_and_anchor(self):
        edges = ~np.eye(5, dtype=bool)
        ok = [True, False, False, True, True]
        self.assertEqual(bands.largest_compatible(ok, edges), [0, 3, 4])
        with self.assertRaises(ValueError):
            bands.largest_compatible([False]*5, edges)
        edges[0, 1] = False
        with self.assertRaises(ValueError):
            bands.largest_compatible(ok, edges)
