import unittest
from unittest.mock import patch

import numpy as np

import portrait_gap_rescue as rescue


def report(n, blocked=(), reject=()):
    edge = ~np.eye(n, dtype=bool)
    for i, j in blocked:
        edge[i, j] = edge[j, i] = False
    return dict(edges=edge.tolist(), diagnostics=[dict(eligible=i not in reject) for i in range(n)])


def states(*values):
    g = np.zeros((len(values), 6))
    g[:, 2] = values
    return g


class SourceTests(unittest.TestCase):
    def test_gap_in_joint_shape(self):
        g = states(0., 2., 2.1, -1.1, 8., 9.)
        rec = report(6, [(0, i) for i in (1, 2, 3, 4)], [4])
        self.assertEqual(rescue.sources(g, rec, [0], 4), [2, 3])

    def test_no_blockage(self):
        self.assertEqual(rescue.sources(states(0., 3.), report(2), [0], 1), [])

    def test_bad_controls(self):
        for count in (0, True, 17):
            with self.assertRaises(ValueError):
                rescue.sources(states(0.), report(1), [0], count)
        for ids in ([], [0, 0], [0, 1], [-1], [True], [2]):
            with self.assertRaises(ValueError):
                rescue.sources(states(0., 1.), report(2, [(0, 1)]), ids, 1)

    def test_bad_graph(self):
        rec = report(2)
        rec['edges'][0][1] = False
        with self.assertRaises(ValueError):
            rescue.sources(states(0., 1.), rec, [0], 1)
        with self.assertRaises(ValueError):
            rescue.sources(states(0., np.nan), report(2), [0], 1)


class MotionTests(unittest.TestCase):
    def test_two_exits(self):
        x = states(2.)[0]
        b = states(1.28, 1.34)
        offsets = rescue.motions(x, b, np.full((2, 4), .02), x-b[0])
        self.assertEqual(offsets.shape, (2, 6))
        self.assertGreater(offsets[0, 2], 0)
        self.assertTrue(np.all((x+offsets[0]*rescue._RESPONSE/rescue.SCALES-b)[:, 2] > .80))
        self.assertFalse(np.array_equal(*offsets))

    def test_displacements_bounded(self):
        rng = np.random.default_rng(9)
        for i in range(32):
            x = rng.normal(size=6)
            x[[0, 4]] = 0.
            b = rng.normal(size=(7, 6))
            t = rng.uniform(0., .08, (7, 4))
            offsets = rescue.motions(x, b, t, x-b[2])
            self.assertTrue((abs(offsets) <= rescue._LIMIT).all())
            self.assertTrue((offsets[:, [0, 4]] >= 0.).all())

    def test_invalid_energy(self):
        with self.assertRaises(ValueError):
            rescue.motions(np.zeros(6), states(0.), -np.ones((1, 4)), np.zeros(6))


class SelectionTests(unittest.TestCase):
    def test_preserves_prior_and_checks_new_pairs(self):
        g = states(0., 1., 2., 3., -4., 10.)
        rec = report(6, [(0, 3), (2, 4)], [5])
        ids, trace = rescue.augment(g, rec, [1, 0], 3)
        self.assertEqual(ids, [1, 0, 4])
        self.assertLess(trace[-1]['worst'], trace[0]['worst'])
        self.assertEqual(rescue.augment(g, rec, [1, 0], 3, 0)[0], [1, 0])

    def test_old_eligible_holes_are_free(self):
        ids, _ = rescue.augment(states(0., .5, 2.), report(3), [0], 3, 1)
        self.assertEqual(ids, [0, 2])

    def test_nonincreasing_nearest_for_all_known_targets(self):
        rng = np.random.default_rng(23)
        g = rng.normal(size=(30, 6))
        refs = rng.normal(size=(64, 6))
        ids, trace = rescue.augment(g, report(30, [(3, 4)]), [1, 0], 12, 4)
        self.assertEqual(len(ids), 6)
        self.assertFalse({3, 4}.issubset(ids))
        dist = np.linalg.norm(refs[:, None]-g[ids], axis=2)
        self.assertTrue(np.all(dist.min(1) <= dist[:, :2].min(1)))
        for name in ('average', 'worst', 'tail'):
            self.assertTrue(np.all(np.diff([r[name] for r in trace]) <= 0.))

    def test_bad_range(self):
        for start, limit in ((0, 1), (2, 1), (1, -1)):
            with self.assertRaises(ValueError):
                rescue.augment(states(0.), report(1), [0], start, limit)

    def test_camera_change_rejected_before_inference(self):
        with self.assertRaises(ValueError):
            rescue.extend(np.zeros((32, 32, 3), 'u1'),
                          [np.ones((512, 512, 3), 'u1')], [None], [0], None, None)

    def test_no_missing_sources(self):
        img = np.zeros((512, 512, 3), 'u1')
        with patch.object(rescue, 'geometry', return_value=states(0.)), \
                patch.object(rescue, 'graph', return_value=(None, report(1))):
            pics, _, rec = rescue.extend(rescue.CAMERA.forward(img), [img], [None], [0], None, None)
        self.assertEqual(len(pics), 1)
        self.assertEqual(rec['steps'], [])
        self.assertEqual(rec['ids'], [0])
