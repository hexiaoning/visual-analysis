from itertools import combinations
import os
import unittest

import numpy as np

import portrait_branch_feedback as branch
from portrait_injective_cover import Cover
from portrait_preimage import BlockMeanCamera


class FeedbackTests(unittest.TestCase):
    def setUp(self):
        y, x = np.indices((512, 512))
        self.guide = np.full((512, 512, 3), 126, 'u1')
        delta = 25*np.sin(x*.4)*np.cos(y*.4)
        self.left = np.uint8(np.rint(self.guide+delta[..., None]))
        self.camera = BlockMeanCamera(16)
        self.raw = self.camera.forward(self.guide)
        self.left = self.camera.project_smooth(self.raw, self.left)
        self.right = self.camera.project_smooth(self.raw, 252-self.left)

    def test_opposition_and_replay(self):
        a, b = branch.feedback(self.raw, self.guide, self.left, self.right)
        c, d = branch.feedback(self.raw, self.guide, self.right, self.left)
        for p, q in ((a, d), (b, c)):
            self.assertTrue(self.camera.contains(self.raw, p))
            np.testing.assert_array_equal(p, q)
        effect = (a.astype(float)-b)*(self.left.astype(float)-self.right)
        self.assertGreater(effect[192:240, 180:320].mean(), 10.)
        self.assertLess(effect[340:380, 180:320].mean(), -10.)

    def test_flat_input_does_not_invent_disagreement(self):
        a, b = branch.feedback(self.raw, *([self.guide]*3))
        np.testing.assert_array_equal(a, self.guide)
        np.testing.assert_array_equal(a, b)

    def test_validate_observation_and_decoder(self):
        for raw in (self.raw[:31], self.raw+1, self.raw.astype(float)):
            with self.assertRaises(ValueError):
                branch.feedback(raw, self.guide, self.left, self.right)
        with self.assertRaises(ValueError):
            branch.rerender(self.raw, [self.guide]*7, lambda x: None, None)

    def test_decoder_reusing_a_buffer(self):
        outputs = iter([self.left, self.right])
        buf = self.guide.copy()

        def decode(x):
            buf[:] = next(outputs)
            return buf

        class Identity:
            def register(self, raw, pic):
                return pic, None

        out = branch.rerender(self.raw, [self.guide]*7, decode, Identity())
        self.assertEqual(len(out), 4)
        self.assertTrue(all(self.camera.contains(self.raw, p) for p in out))
        np.testing.assert_array_equal(out[0], out[1])
        np.testing.assert_array_equal(out[2], out[3])
        self.assertFalse(np.array_equal(out[0], out[2]))

    @unittest.skipUnless(os.environ.get('PORTRAIT_COVER_DLL'), 'Requires Win64 solver')
    def test_extension_optimality(self):
        rng = np.random.default_rng(723)
        cover = Cover(os.environ['PORTRAIT_COVER_DLL'])
        for _ in range(40):
            edges = np.triu(rng.random((27, 27)) < .5, 1)
            edges = edges | edges.T
            edges[:23, :23] = False
            valid = rng.random(27) < .8
            valid[0] = True
            cost = np.triu(rng.random((27, 27)), 1)
            cost += cost.T.copy()
            graph = dict(edges=edges.tolist(), diagnostics=[dict(eligible=bool(v)) for v in valid])
            groups = branch.selections(graph, cost, cover)
            old = groups['whole']
            self.assertEqual(len(old), 1)
            options = []
            for mask in range(16):
                ids = old+[23+i for i in range(4) if mask & (1 << i)]
                if valid[ids].all() and all(edges[i, j] for i, j in combinations(ids, 2)):
                    penalty = cost[valid][:, ids].min(1)
                    options.append((-len(ids), penalty.max(), penalty.mean(), ids))
            self.assertEqual(groups['extended'], min(options)[-1])
            self.assertGreaterEqual(len(groups['joint']), len(groups['extended']))

    def test_feedback_group_replaces_conflicts(self):
        edges = ~np.eye(27, dtype=bool)
        edges[23:, :3] = False
        edges[:3, 23:] = False
        cost = np.ones((27, 27))-np.eye(27)
        graph = dict(edges=edges, diagnostics=[dict(eligible=True) for _ in range(27)])
        self.assertEqual(branch.with_feedback(graph, cost), list(range(3, 27)))
        for j in range(23, 27):
            graph['diagnostics'][j]['eligible'] = False
        self.assertEqual(branch.with_feedback(graph, cost), list(range(23)))
        with self.assertRaises(ValueError):
            branch.with_feedback(graph, cost[:, :-1])

    def test_feedback_ranking_without_reference(self):
        from portrait_compatible_cover import maximal

        rng = np.random.default_rng(627)
        for _ in range(12):
            edges = np.triu(rng.random((27, 27)) < .35, 1)
            valid = rng.random(27) < .82
            valid[25] = True
            cost = np.triu(rng.random((27, 27)), 1)
            cost = cost+cost.T
            graph = dict(edges=edges | edges.T, diagnostics=[dict(eligible=bool(i)) for i in valid])
            got = branch.with_feedback(graph, cost)
            possible = []
            for group in maximal(graph):
                if any(i >= 23 for i in group):
                    errors = [min(cost[j, i] for i in group) for j in np.flatnonzero(valid)]
                    possible.append((max(errors), np.mean(errors), -len(group), group))
            self.assertEqual(got, list(min(possible)[-1]))
