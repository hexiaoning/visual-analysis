import os
import unittest

import numpy as np

import portrait_region_transfer as transfer


class Tests(unittest.TestCase):
    def test_keep_and_measure(self):
        # The nearest addition is ineligible and the second nearest is a duplicate.
        states = np.array([[v]*6 for v in [0., 1., 1., .99, .85, .5]])
        edges = ~np.eye(6, dtype=bool)
        edges[0, 3] = edges[3, 0] = False
        good = np.array([True, True, False, True, True, True])
        ids, gains = transfer.retain(states, [0], good, edges, 2, 4)
        self.assertEqual(ids, [0, 4, 5])
        self.assertGreater(gains[0], 0.)
        self.assertEqual(gains[1], 0.)

    def test_iris_and_lips(self):
        a = np.random.default_rng(731).integers(0, 256, (512, 512, 3), np.uint8)
        z = np.zeros((2, 9))
        z[1, 6] = 1.1
        z[1, 8] = 1.1
        margin = transfer.margins([a, 255-a], z)[:, 0, 1]
        self.assertTrue(margin[0] >= 1. > max(margin[1:]))
        z[:, 4] = .55
        self.assertGreaterEqual(transfer.margins([a, 255-a], z)[2, 0, 1], 1.)
        self.assertFalse(transfer.margins([a, a], z).any())

    def test_replay(self):
        raw = np.full((32, 32, 3), 124, np.uint8)
        p = np.indices((512, 512))[0] % 2*40-20
        bands = np.mgrid[112:432, 112:400][0][..., None]
        parents = [np.repeat((124+k*p).astype('u1')[..., None], 3, 2) for k in (1, 0, -1)]
        q = transfer.compose(raw, parents, [np.clip((bands-h)/24, 0., 1.) for h in (240, 317)])
        self.assertTrue(transfer.joint.CAMERA.contains(raw, q))
        for i, y in enumerate((202, 290, 358)):
            np.testing.assert_array_equal(q[y, 240], parents[i][y, 240])

    def test_foreign_parent(self):
        raw = np.zeros((32, 32, 3), np.uint8)
        with self.assertRaises(ValueError):
            transfer.extend(raw, [np.ones((512, 512, 3), np.uint8)], [None], [0], None, None)


@unittest.skipUnless(os.environ.get('PORTRAIT_TRANSFER_DLL'), 'native planner required')
class Native(unittest.TestCase):
    def setUp(self):
        self.planner = transfer.Transfer(os.environ['PORTRAIT_TRANSFER_DLL'])
        self.states = np.zeros((3, 6))
        self.states[1] = 2.
        self.states[2, :2] = 2.
        self.vis = np.zeros((3, 3, 3))
        self.vis[0, 2, 0] = 1.15
        self.seams = np.zeros((2, 3, 3))

    def plan(self, **kwargs):
        return self.planner.proposals(self.states, self.vis, self.seams,
                                      [True]*3, [True, False, False], **kwargs)

    def test_search(self):
        self.assertEqual(self.plan(trials=0), [])
        p = self.plan()
        self.assertEqual(len(p), 2)
        self.assertEqual(p[1]['witness'], 2)
        self.assertEqual(p[1]['parents'], [2, 0, 0])
        self.assertEqual(p[0]['parents'], [2, 1, 1])
        self.assertEqual(p[0]['witness'], 1)
        self.seams[0, 2, 1] = 2.
        self.assertNotIn([2, 1, 1], [row['parents'] for row in self.plan()])
        self.vis[0, 2, 0] = .9
        self.assertEqual(self.plan(), [])

    def test_input_checks(self):
        with self.assertRaises(ValueError):
            self.plan(trials=49)
        self.states[1, 2] = np.nan
        with self.assertRaises(ValueError):
            self.plan()
        self.states = self.states[:, 1:]
        with self.assertRaises(ValueError):
            self.plan()
