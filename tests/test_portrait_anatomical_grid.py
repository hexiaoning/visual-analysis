import io
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

import portrait_anatomical_grid as grid
import portrait_eye_balance as balance
import portrait_appearance_screen as screen
import portrait_generator_shapes as generator
import portrait_motion_candidates as entry


def points():
    p = np.full((98, 2), [256., 302.])
    for start, x, brow in [(60, 192, 33), (68, 320, 42)]:
        p[start:start+8] = x, 240.
        p[start+1:start+4, 1] -= 7.
        p[start+5:start+8, 1] += 7.
        p[brow:brow+9] = x, 209.
    p[55], p[59] = [226., 300.], [286., 300.]
    p[76], p[82] = [204., 367.], [308., 367.]
    p[89:92], p[93:96] = [256., 362.], [256., 372.]
    return p


class AnatomyTests(unittest.TestCase):
    def test_main_effects_orthogonal_and_balanced(self):
        a = np.array(grid.SIGNS)
        np.testing.assert_array_equal(a.sum(axis=0), np.zeros(6))
        np.testing.assert_array_equal(a.T@a, 8*np.eye(6))
        self.assertEqual(len(set(grid.SIGNS)), 8)

    def test_state_controls_and_closed_features(self):
        x = grid.changes(np.array([0., 50., 95., 200., 0., 9.]))
        np.testing.assert_allclose(abs(x).max(0), [0., 11., 10., 14., 0., 8.])
        self.assertEqual(grid.changes([2., 20., 30., 40., 3., 2.]).shape, (8, 6))
        for bad in [np.zeros(7), np.full(6, np.nan)]:
            with self.assertRaises(ValueError):
                grid.changes(bad)

    def test_identity_and_reduction_for_folding_velocity(self):
        zero = np.zeros((128, 128, 2), np.float32)
        identity, step = grid._sample_grid(zero)
        np.testing.assert_array_equal(identity, generator.grid((), (0., 0., 0.)))
        self.assertEqual(step, 1.)
        zero[38:44, 45, 0] = 80.
        _, step = grid._sample_grid(zero)
        self.assertLess(step, 1.)
        with self.assertRaises(ValueError):
            grid._sample_grid(zero[:45])

    def test_both_orientations_on_sampling_grid(self):
        count = 0
        for view, step in grid.grids(points()):
            self.assertEqual(view.dtype, np.float32)
            self.assertGreater(step, 0.)
            coords = (view[0]+1.)*64.-.5
            dy, dx = np.diff(coords, axis=0), np.diff(coords, axis=1)
            for a, b in ((dx[:-1], dy[:, :-1]), (dx[1:], dy[:, 1:])):
                det = a[..., 0]*b[..., 1]-a[..., 1]*b[..., 0]
                self.assertGreaterEqual(det.min(), .409)
                self.assertLessEqual(det.max(), 2.451)
            np.testing.assert_array_equal(view[:, :8], generator.grid((), (0., 0., 0.))[:, :8])
            count += 1
        self.assertEqual(count, 8)

    def test_replay_after_feature_motion(self):
        center = np.full((512, 512, 3), 90, np.uint8)
        raw = center[:16, :16]
        with (patch.object(grid.geometry, 'locate', return_value=points()),
              patch.object(grid, 'SIGNS', grid.SIGNS[:1])):
            log = []
            (out, cost), = grid.render(raw, center, (), None, lambda _: center+20, log=log)
            self.assertEqual(len(log), 1)
            self.assertGreater(cost, 0.)
            self.assertTrue(grid.joint.BlockMeanCamera(32).contains(raw, out))
            with self.assertRaises(ValueError):
                list(grid.render(raw, center+2, (), None, None))
            with self.assertRaises(ValueError):
                list(grid.render(raw, center, (), None, lambda _: raw))

    def test_bad_geometry_yields_no_extras(self):
        pic = np.full((512, 512, 3), 128, np.uint8)
        with patch.object(grid.geometry, 'locate', return_value=np.zeros((98, 2))):
            self.assertEqual(list(grid.render(pic[:32, :32], pic, (), None, None)), [])

    def test_screen_and_aligned_paths_use_landmarks(self):
        pic = np.full((512, 512, 3), 120, np.uint8)
        infer = object()
        with (patch.object(entry.style, 'split_runner', return_value=(None, None, ['CPU'])),
              patch.object(entry.generator, '_prepare', return_value=((), pic)),
              patch.object(entry.style, 'screen_input', return_value=pic[:32, :32]),
              patch.object(screen, 'select', return_value=[]),
              patch.object(grid, 'render', return_value=[]) as render):
            screen.predict(pic, None, None, None, infer, anatomy=True, cpu=True)
            rows, _ = entry.predict(pic[:32, :32], None, infer, None, mode='anatomy', cpu=True)
            self.assertEqual(len(rows), 1)
            self.assertEqual(render.call_count, 2)
            self.assertTrue(all(c.args[3] is infer for c in render.call_args_list))

    def test_no_mixing_models(self):
        with (patch.object(sys, 'argv', ['app', 'a', 'b', '--models', 'c', '--landmarks', 'd',
                                         '--joint-heads', 'e', '--directions', 'f', '--anatomy']),
              patch.object(sys, 'stderr', io.StringIO())):
            with self.assertRaises(SystemExit):
                screen.main()
        with (patch.object(sys, 'argv', ['app', 'a', 'b', '--mode', 'anatomy', '--joint-heads', 'c',
                                         '--gfpgan', 'd']),
              patch.object(Path, 'read_bytes', return_value=b'x'),
              patch.object(entry.cv2, 'imdecode', return_value=np.zeros((32, 32, 3), np.uint8)),
              patch.object(sys, 'stderr', io.StringIO())):
            with self.assertRaises(SystemExit):
                entry.main()

class EyeBalanceTests(unittest.TestCase):
    def setUp(self):
        self.pair = np.array([[[19., 48.], [11., 50.]], [[18., 47.], [10., 51.]]])

    def test_asymmetry_requires_consistent_measurements(self):
        change = balance.correction(self.pair)
        self.assertLess(change[0], 0.)
        self.assertGreater(change[1], 0.)
        self.assertTrue(np.all(np.abs(change) <= self.pair[0, :, 0]*.45))
        self.assertIsNone(balance.correction(None))
        for heights in [([8., 2.], [9., 3.]), ([16., 15.], [16., 15.]),
                        ([8., 15.], [16., 9.]), ([18., 8.], [21., 10.])]:
            pair = self.pair.copy()
            pair[:, :, 0] = heights
            self.assertIsNone(balance.correction(pair))

    def test_resampling_preserves_mouth_and_background(self):
        pic = np.random.default_rng(3).integers(0, 256, (512, 512, 3), np.uint8)
        p = points()
        for start, x in [(60, 192), (68, 320)]:
            p[start, 0], p[start+4, 0] = x-24., x+24.
        result = balance._warp(pic, p, self.pair[0], balance.correction(self.pair))
        self.assertIsNotNone(result)
        np.testing.assert_array_equal(result[280:], pic[280:])
        np.testing.assert_array_equal(result[:190], pic[:190])
        self.assertFalse(np.array_equal(result, pic))

    def test_no_regression_or_duplicate_permitted(self):
        base, updated = object(), object()
        initial = dict(mean=.90, correlation=.92)
        narrowed = self.pair.copy()
        narrowed[:, :, 0] = [16., 14.]
        for metric, accept in [(dict(mean=.86, correlation=.92), True), (initial, False), (initial, True)]:
            with (patch.object(balance, '_pair', side_effect=[(None, self.pair), (None, narrowed)]),
                  patch.object(balance, '_warp', return_value=updated),
                  patch.object(balance.shared, 'supported', return_value=True),
                  patch.object(balance.shared, 'measure', return_value=metric),
                  patch.object(balance.atlas, 'select', return_value=[updated] if accept else [])):
                original = [(0, base, initial)]
                rows = balance.alternative(None, original, None)
                self.assertIs(rows[0][1], updated if accept and metric is initial else base)
                self.assertIs(original[0][1], base)
