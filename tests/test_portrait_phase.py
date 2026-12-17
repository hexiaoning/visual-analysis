from itertools import combinations
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import cv2
import numpy as np

import portrait_phase_candidates as cli
import portrait_phase_consensus as phase
import portrait_phase_cover as cover
import portrait_phase_eyes as eyes
import portrait_phase_detail as detail
from portrait_preimage import BlockMeanCamera


def head(_):
    return np.zeros((1, 4, 16, 32, 32), np.float32)


class PhaseTests(unittest.TestCase):
    def setUp(self):
        self.raw = np.full((32, 32, 3), 122, np.uint8)
        self.pic = np.full((512, 512, 3), 122, np.uint8)

    def test_shifts_undo_inside_common_field(self):
        x = np.random.default_rng(11).integers(0, 256, self.pic.shape, dtype=np.uint8)
        y = phase._translate(phase._translate(x, -6, 5), 6, -5)
        np.testing.assert_array_equal(y[6:-6, 6:-6], x[6:-6, 6:-6])

    def test_flip_and_camera(self):
        def render(x, *_):
            yield cv2.resize(x, (128, 128), interpolation=cv2.INTER_NEAREST)

        for side in (16, 32):
            x = self.raw[:side, :side].copy()
            x[:, 2:5] = 197
            before = x.copy()
            with patch.object(phase.innovation, 'guides', render), patch.object(phase.joint, 'candidates', render):
                rows = list(phase.phases(x, head, None, lambda p: [p], lambda args: args[0]))
            self.assertEqual(len(rows), 4)
            for p, err in rows:
                np.testing.assert_array_equal(BlockMeanCamera(512//side).forward(p), before)
                self.assertLess(err, 4.)
                self.assertGreater(p[256, 512*3//side, 0], 180)
            np.testing.assert_array_equal(x, before)

    def test_decoder_output_contract(self):
        with patch.object(phase.innovation, 'guides', side_effect=lambda *_: iter([self.pic])):
            with self.assertRaises(ValueError):
                next(phase.phases(self.raw, head, None, lambda p: [p], lambda _: self.raw))

    def test_fusion_identical(self):
        copy, donor, cost = phase.consensus(self.raw, [self.pic]*6)
        self.assertEqual((donor, cost), (0, 0.))
        np.testing.assert_array_equal(copy, self.pic)

    def test_robust_to_outlier(self):
        stripe = self.pic.copy()
        stripe[224:232] += 100
        stripe[232:240] -= 100
        out, donor, cost = phase.consensus(self.raw, [stripe]+[self.pic]*5)
        self.assertNotEqual(donor, 0)
        self.assertLess(np.abs(out.astype(float)-122).mean(), 1.)
        self.assertTrue(BlockMeanCamera(16).contains(self.raw, out))

    def test_foreign_proposal(self):
        with self.assertRaises(ValueError):
            phase.consensus(self.raw, [self.pic]*5+[self.pic+1])
        with self.assertRaises(ValueError):
            phase.consensus(self.raw, [self.pic]*5)
        with self.assertRaises(ValueError):
            cover.assess(self.raw, [self.pic]*14+[self.pic+2], [0.]*15)

    def test_screen_requires_same_observation(self):
        with self.assertRaises(ValueError):
            cover.assess(self.raw, [self.pic]*15, [1.]*15, screen=self.pic)

    def test_eye_outlier_penalty(self):
        line = self.pic.copy()
        line[220:226, 143:345] = 24
        images = [self.pic]*4+[line]
        distances, penalty = cover.evidence(images, [0, 1, 2, 3])
        self.assertGreater(penalty[4], penalty[0])
        np.testing.assert_allclose(distances, distances.T)
        np.testing.assert_array_equal(distances.diagonal(), 0.)
        with self.assertRaises(ValueError):
            cover.evidence(images, [])

    def test_block_cli_and_files(self):
        with tempfile.TemporaryDirectory() as folder:
            src, out = Path(folder)/'blocks.png', Path(folder)/'result'
            src.write_bytes(cv2.imencode('.png', self.raw)[1].tobytes())
            args = ['phase', str(src), str(out), '--blocks', '--joint-heads', 'head',
                    '--models', 'here', '--edge', 'edge.onnx', '--cpu']
            with patch.object(sys, 'argv', args), patch.object(cli.joint, 'runner'), \
                    patch.object(cli.innovation, 'load'), \
                    patch.object(cli, 'predict', return_value=([(1, self.pic, 2.)], ['CPU'])):
                cli.main()
            result = json.loads((out/'results.json').read_text())
            self.assertEqual(result['hypotheses'][0]['index'], 1)
            np.testing.assert_array_equal(cv2.imdecode(np.frombuffer(
                (out/'replay-1.png').read_bytes(), np.uint8), 1), self.raw)

    def test_cpu_retry(self):
        with patch.object(cli.style, 'split_runner', side_effect=[RuntimeError(), (1, 2, ['CPU'])]) as runner, \
                patch.object(cli, 'pool', return_value=([], [])), patch.object(cover, 'assess', return_value=[]):
            self.assertEqual(cli.predict(self.raw, None, None, 'net'), ([], ['CPU']))
            self.assertEqual([c.args[1] for c in runner.call_args_list], ['GPU', 'CPU'])


class EyeTests(unittest.TestCase):
    def setUp(self):
        self.base = np.full((512, 512, 3), 120, np.uint8)
        self.donor = self.base.copy()
        self.donor[232:238, 168:211] = 210
        self.donor[232:238, 302:343] = 210

    def test_repair_respects_one_eye(self):
        img = eyes.repair(self.base, self.donor, [True, False])
        np.testing.assert_array_equal(img[:, 292:], self.base[:, 292:])
        np.testing.assert_array_equal(img[325:], self.base[325:])
        self.assertGreater(int(img[235, 192, 0]), 180)
        np.testing.assert_array_equal(self.base, np.full_like(img, 120))

    def test_one_scale_is_insufficient(self):
        gaps = np.array([[.41, .1], [.05, .8]])
        self.assertFalse(eyes.unsupported(gaps).any())
        gaps[1, 0] = .19
        np.testing.assert_array_equal(eyes.unsupported(gaps), [True, False])

    def test_third_nearest(self):
        data = [np.full((2, 3), f) for f in (.1, .2, .6, .7, .3, .5)]
        with patch.object(eyes.patterns, 'gaps', side_effect=data):
            np.testing.assert_allclose(eyes.disagreement(self.base, [None]*6), .3)
        with self.assertRaises(ValueError):
            eyes.disagreement(self.base, [])

    def test_empty_review(self):
        self.assertEqual(eyes.review(self.base, [], [], None), [])
        with self.assertRaises(ValueError):
            eyes.review(self.base, [self.base], [(0, self.base, {})], None)
        with self.assertRaises(ValueError):
            eyes.repair(self.base, self.base, [True])

    def test_review_rejects_persistent_disagreement(self):
        with patch.object(eyes, 'disagreement', return_value=np.ones((2, 2))):
            result = eyes.review(self.base, [self.base]*15, [(1, self.base, {})], None)
        self.assertEqual(result, [])

    def test_guard_uses_rendered_image(self):
        with patch.object(cli.style, 'split_runner', return_value=(1, 2, ['CPU'])), \
                patch.object(cli, 'pool', return_value=([self.base], [0.])), \
                patch.object(cover, 'assess', return_value=[(0, self.base, {})]), \
                patch.object(eyes, 'adjust', return_value=[]) as adjust:
            with self.assertRaises(ValueError):
                cli.predict(None, head, None, 'net', check_eyes=True)
            result, _ = cli.predict(None, head, None, 'net', screen=self.base, check_eyes=True)
            self.assertFalse(result)
            self.assertIs(adjust.call_args.args[0], self.base)


class DetailTests(unittest.TestCase):
    def test_native_scale_input_and_color(self):
        x = np.full((512, 512, 3), [71, 90, 110], np.uint8)
        x[210:220, 155:335] += 25
        captured = []

        def encode(pic):
            captured.append(pic.copy())
            return [pic]

        corrected, direct = detail.recover(x, encode, lambda args: args[0].copy())
        np.testing.assert_array_equal(direct, x)
        np.testing.assert_array_equal(captured[0], x)
        np.testing.assert_array_equal(corrected[:50], x[:50])
        shift = corrected.astype(int)-x
        self.assertTrue(np.any(shift))
        np.testing.assert_array_equal(shift[..., 0], shift[..., 1])
        np.testing.assert_array_equal(shift[..., 1], shift[..., 2])

    def test_blank_image_never_adds_details(self):
        x = np.full((512, 512, 3), 130, np.uint8)
        noise = np.random.default_rng(5).integers(0, 256, x.shape, dtype=np.uint8)
        result, _ = detail.recover(x, lambda p: [p], lambda _: noise)
        np.testing.assert_array_equal(result, x)
        self.assertEqual(detail.include(x, [], result, None), [])
        with self.assertRaises(ValueError):
            detail.include(x, [(20, x, {})], result, None)

    def test_incompatible_source(self):
        with self.assertRaises(ValueError):
            cli.predict(None, None, None, 'net', full_detail=True)

    def test_preserve_multiple_distinct_alternatives(self):
        x = np.full((512, 512, 3), 120, np.uint8)
        rows = [(1, x, {}), (2, x, {})]
        with patch.object(cover.shared, 'measure', return_value=dict(
                correlation=.99, mean=.98, pre_detail=1.5, detail=2., min=.8)):
            self.assertIs(detail.include(x, rows, x, None), rows)


class CoverTests(unittest.TestCase):
    def test_better_duplicate_can_replace_anchor(self):
        d = np.abs(np.subtract.outer([0., .02, .03, 1.], [0., .02, .03, 1.]))
        ids = cover.choose(d, np.zeros(4), np.ones(4), range(4), lambda i, j: d[i, j] > .1, 2)
        self.assertEqual(ids, [1, 3])

    def test_enumeration_matches_exhaustive_solution(self):
        rng = np.random.default_rng(88)
        for _ in range(10):
            values = rng.normal(size=(9, 6))
            d = np.linalg.norm(values[:, None]-values[None], axis=2)
            risk = rng.random(9)
            weights = rng.random(9)
            ids = cover.choose(d, risk, weights, range(9), lambda i, j: d[i, j] >= 3., 4)

            def objective(group):
                loss = np.min([d[:, i]+risk[i] for i in group], 0)
                return (np.average(loss, weights=weights)+.22*loss.max()+.18*max(risk[list(group)]),
                        len(group), list(group))

            feasible = [group for k in range(1, 5) for group in combinations(range(9), k)
                        if all(d[i, j] >= 3. for i, j in combinations(group, 2))]
            self.assertEqual(ids, list(min(feasible, key=objective)))

    def test_bad_data(self):
        d = np.eye(3)
        for weights in (np.zeros(3), np.ones(3)*np.nan, -np.ones(3)):
            with self.assertRaises(ValueError):
                cover.choose(d, np.zeros(3), weights, range(3), lambda *_: True, 2)
        for ids in ([0, 0], [4], []):
            with self.assertRaises(ValueError):
                cover.choose(d, np.zeros(3), np.ones(3), ids, lambda *_: True, 2)

    def test_fixed_budget_never_relaxes_distinctness(self):
        with self.assertRaises(ValueError):
            cover.choose(np.zeros((3, 3)), np.zeros(3), np.ones(3), range(3),
                         lambda *_: False, 2, exact=True)
