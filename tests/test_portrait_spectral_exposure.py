import unittest

import cv2
import numpy as np

import portrait_spectral_exposure as fusion


class ExposureTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pic = np.random.default_rng(812).integers(48, 209, (512, 512, 3), dtype='u1')

    def test_direction_can_be_recovered_without_using_the_replay_code(self):
        for vertical in (True, False):
            kernel = np.ones((1, 12), 'f')/12.
            photo = cv2.filter2D(self.pic, -1, kernel.T if vertical else kernel)
            photo = cv2.GaussianBlur(photo, (0, 0), 1.4)
            fit = fusion.estimate(photo, [self.pic])
            self.assertEqual(fit['degrees'], 90 if vertical else 0)
            self.assertLessEqual(abs(fit['length']-12.), 4.)

    def test_color_and_dc(self):
        q = np.empty_like(self.pic)
        q[:] = [0, 100, 255]
        model = fusion.Exposure(16, 45, 2.3)
        self.assertTrue(np.array_equal(q, model.replay(q)))
        self.assertTrue(np.array_equal(q, next(model.fuse(q, [q]))))

    def test_dc_offset_is_removed(self):
        model = fusion.Exposure(12, 15, 2.3)
        y = model.replay(self.pic)
        proposal = self.pic+np.uint8(20)
        result = next(model.fuse(y, [proposal]))
        self.assertLess(abs(np.mean(result)-np.mean(self.pic)), 1.)

    def test_preserve_nullspace(self):
        # A horizontal 8-pixel wave vanishes under a length-8 box.
        a = np.tile(np.array([80, 90, 130, 140, 160, 150, 110, 100], 'u1'), 64)
        q = np.broadcast_to(a[None, :, None], (512, 512, 3)).copy()
        model = fusion.Exposure(8., 0, .65)
        y = np.full_like(q, 120)
        self.assertLessEqual(np.abs(model.replay(q)[64:-64, 64:-64].astype(int)-120).max(), 1)
        out = next(model.fuse(y, [q]))
        np.testing.assert_allclose(out[96:-96, 96:-96], q[96:-96, 96:-96], rtol=0., atol=1.)

    def test_mismatch_falls_and_preserves_order(self):
        p = cv2.GaussianBlur(self.pic, (0, 0), .8)
        y = fusion.Exposure(8., 90, .65).replay(p)
        proposals = [p+np.uint8(15), p-np.uint8(15)]
        results, info = fusion.condition(y, proposals)
        self.assertTrue(np.isfinite(info['loss']))
        self.assertEqual(len(results), 2)
        for i, (out, replay, audit) in enumerate(results):
            self.assertEqual(audit['index'], i)
            self.assertLess(audit['after'], audit['before'])
            self.assertEqual(out.shape, replay.shape)
            self.assertEqual(out.dtype, np.uint8)

    def test_reject_invalid(self):
        for settings in ((-1, 0, 1), (0, 180, 1), (0, 0, np.nan)):
            with self.assertRaises(ValueError):
                fusion.Exposure(*settings)
        for proposals in ([], [self.pic.astype(float)], [self.pic[:300]], [np.zeros_like(self.pic)]):
            with self.assertRaises(ValueError):
                fusion.estimate(self.pic, proposals)


class AdmissionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pic = np.random.default_rng(321).integers(48, 209, (512, 512, 3), dtype='u1')

    def test_drop_pairs_that_coalesced(self):
        edge = ~np.eye(6, dtype=bool)
        for j in (1, 2):
            edge[0, j] = edge[j, 0] = False
        graph = dict(edges=edge, diagnostics=[dict(eligible=(i != 5)) for i in range(6)])
        checks = [dict(before=6., after=float(i)) for i in (1, 4, 5, 6, 7, 3)]
        self.assertEqual(fusion.select(graph, checks, list(range(6))), [1, 2, 3])
        self.assertEqual(fusion.select(graph, checks, [0, 2]), [0])
        self.assertEqual(fusion.select(graph, checks, [4, 5]), [])
        with self.assertRaises(ValueError):
            fusion.select(graph, checks, [1, 1])

    def test_subset_against_exhaustive_order(self):
        import itertools
        rng = np.random.default_rng(114)
        for n in range(1, 11):
            edge = np.triu(rng.random((n, n)) > .35, 1)
            edge |= edge.T
            eligible = rng.random(n) > .15
            graph = dict(edges=edge, diagnostics=[dict(eligible=e) for e in eligible])
            errors = rng.random(n)
            checks = [dict(before=.85, after=float(v)) for v in errors]
            oracle = min((-size, sum(errors[i] for i in group))
                         for size in range(n+1) for group in itertools.combinations(range(n), size)
                         if all(eligible[i] and errors[i] <= .85 for i in group)
                         and all(edge[i, j] for i, j in itertools.combinations(group, 2)))
            ids = fusion.select(graph, checks, list(range(n)))
            self.assertEqual(-len(ids), oracle[0])
            self.assertAlmostEqual(sum(errors[i] for i in ids), oracle[1])

    def test_unrelated_thumbnail(self):
        image = np.zeros((512, 512, 3), 'u1')
        with self.assertRaises(ValueError):
            fusion.predict(image, lambda q: ([('x', image+1)], dict(ids=[0])), None)

    def test_remeasurement_uses_the_correct_camera(self):
        from unittest.mock import patch
        import portrait_expression_sampler as sampler

        a = self.pic
        b = a+np.uint8(1)
        c = a+np.uint8(12)
        with patch.object(sampler.gaze, 'measure', return_value=np.zeros(9)):
            with self.assertRaises(ValueError):
                sampler.graph([a, b], [None, None])
            _, data = fusion._exposure_graph([a, b, c], [None]*3)
        self.assertTrue(data['diagnostics'][1]['eligible'])
        self.assertFalse(data['diagnostics'][2]['eligible'])
        self.assertFalse(data['edges'][0][1])

    def test_replay_selection_after_fusion(self):
        from unittest.mock import patch
        import portrait_expression_sampler as sampler
        from portrait_joint_envelopes import CAMERA

        observed = self.pic
        other = observed.copy()
        other[:, ::2], other[:, 1::2] = observed[:, 1::2], observed[:, ::2]
        calls = []

        def generate(q):
            calls.append(q)
            return [('a', observed), ('b', other)], dict(ids=[2, 7])

        with patch.object(sampler.gaze, 'measure', return_value=np.zeros(9)), \
                patch('portrait_joint_envelopes.locate', return_value=None):
            gallery, info = fusion.predict(observed, generate, None)
        self.assertEqual(len(calls), 1)
        np.testing.assert_array_equal(calls[0], CAMERA.forward(observed))
        self.assertEqual(len(info['checks']), 2)
        self.assertLessEqual(len(gallery), 1)

    def test_correction_bandwidth_only_affects_update(self):
        import numpy as np
        wide = fusion.Exposure(16, 90, .65)
        narrow = fusion.Exposure(16, 90, .65, band_limited=True)
        np.testing.assert_array_equal(wide.h, narrow.h)
        self.assertEqual(wide.gain[0, 0], narrow.gain[0, 0])
        self.assertTrue((abs(narrow.gain) <= abs(wide.gain)).all())
        self.assertLess(abs(narrow.gain[0, 80, 0]), .03*abs(wide.gain[0, 80, 0]))
        y = wide.replay(self.pic)
        a = next(narrow.fuse(y, [self.pic]))
        self.assertLess(np.mean(abs(a.astype(float)-self.pic)), .5)
        with self.assertRaises(ValueError):
            fusion.Exposure(16, 90, .65, band_limited=1)
