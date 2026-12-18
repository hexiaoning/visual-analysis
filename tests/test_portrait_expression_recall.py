import unittest

import numpy as np

import portrait_expression_recall as recall


class RecallTests(unittest.TestCase):
    def setUp(self):
        self.adj = ~np.eye(17, dtype=bool)
        self.row = dict(baseline=[3, 0], edges=self.adj,
                        states=np.random.default_rng(71).normal(size=(17, 9)),
                        diagnostics=[dict(eligible=i != 13) for i in range(17)])

    def test_extension(self):
        self.adj[3, 14] = self.adj[14, 3] = False
        ids = recall.extend(self.row)
        self.assertEqual(ids, [3, 0, 15, 16])
        self.adj[15, 16] = self.adj[16, 15] = False
        ids = recall.extend(self.row)
        self.assertEqual(ids[:2], [3, 0])
        self.assertEqual(len(ids), 3)

    def test_malformed(self):
        self.adj[1, 2] = False
        with self.assertRaises(ValueError):
            recall.extend(self.row)
        self.adj[2, 1] = False
        self.row['baseline'] = [0, 0]
        with self.assertRaises(ValueError):
            recall.extend(self.row)

    def test_exact_replay_and_boundary(self):
        raw = np.full((32, 32, 3), 128, 'u1')
        anchor = np.full((512, 512, 3), 128, 'u1')
        pic = anchor.copy()
        pic[144:152, 160:352] = 192
        pic[152:160, 160:352] = 64
        out = recall.soften(raw, anchor, pic)
        np.testing.assert_array_equal(raw, recall.CAMERA.forward(out))
        np.testing.assert_array_equal(anchor[:131], out[:131])
        np.testing.assert_array_equal(anchor[413:], out[413:])
        np.testing.assert_array_equal(anchor[:, :131], out[:, :131])
        np.testing.assert_array_equal(anchor[:, 381:], out[:, 381:])
        self.assertLess(np.max(abs(out[144].astype(float)-out[143])), 64)

    def test_anchor_and_rejection(self):
        raw = np.full((32, 32, 3), 80, 'u1')
        p = np.full((512, 512, 3), 80, 'u1')
        out = recall.soften(raw, p, p)
        np.testing.assert_array_equal(out, p)
        self.assertFalse(np.shares_memory(out, p))
        with self.assertRaises(ValueError):
            recall.soften(raw, p, p+1)
