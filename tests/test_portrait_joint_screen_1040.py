import unittest

import numpy as np

from portrait_joint_screen_1040 import adaptive, consolidate, restore_contrast, select_candidates


class JointScreenTests(unittest.TestCase):
    def setUp(self):
        self.x = np.random.default_rng(40).integers(0, 256, (512, 512, 3), dtype='uint8')

    def test_unanimous(self):
        out = consolidate(self.x, [self.x] * 4)
        self.assertEqual(out.shape, (1, 512, 512, 3))
        np.testing.assert_array_equal(out[0], self.x)
        np.testing.assert_array_equal(restore_contrast(self.x, self.x), self.x)

    def test_lighting_alone_does_not_create_modes(self):
        a = np.full_like(self.x, 100)
        out = consolidate(a, [a+10, a-10])
        self.assertEqual(len(out), 1)
        np.testing.assert_array_equal(out[0], a)

    def test_coherent_pair(self):
        a = np.roll(self.x, 1, axis=1)
        b = np.roll(self.x, 4, axis=0)
        out = consolidate(self.x, [a, b])
        self.assertEqual(out.shape, (3, 512, 512, 3))
        self.assertEqual(out.dtype, np.uint8)
        np.testing.assert_array_equal(out, consolidate(self.x, [b, a])[[0, 2, 1]])

    def test_invalid(self):
        for pool in ([], [self.x]*5, [self.x[:, :10]], [self.x.astype(float)]):
            with self.assertRaises(ValueError):
                consolidate(self.x, pool)

    def test_mutual_checks(self):
        rows = [dict(eye=.8, train=.9, detector=.6, clear=True) for _ in range(5)]
        rec = dict(rows=rows, links=[[1, 2], [1, 3], [1, 4], [2, 4]])
        self.assertEqual(select_candidates(rec), [1, 2])
        rows[1]['clear'] = False
        self.assertEqual(select_candidates(rec), [2, 4])
        rows[4]['eye'] = .1
        self.assertEqual(select_candidates(rec), [0])
        for row in rows:
            row['clear'] = False
        self.assertEqual(select_candidates(rec), [])
        rows[1]['train'] = np.nan
        with self.assertRaises(ValueError):
            select_candidates(rec)

    def test_pair_not_lost_to_center(self):
        rows = [dict(eye=.8, train=.9, detector=.6, clear=True) for _ in range(5)]
        rec = dict(rows=rows, links=[[2, 3], [1, 4]])
        self.assertEqual(select_candidates(rec), [1])
        self.assertEqual(select_candidates(rec, maximize_coverage=True), [2, 3])
        rows[2]["eye"] = .4
        self.assertEqual(select_candidates(rec, maximize_coverage=True), [1])

    def test_no_sharp_estimates(self):
        flat = np.full_like(self.x, 100)
        # A zero calibration direction rejects every estimate.
        frames, record = adaptive(flat, [flat]*5, (np.zeros(9), np.zeros(9)), lambda _: .8)
        self.assertEqual(record['joint'], [])
        np.testing.assert_array_equal(frames, [flat]*5)