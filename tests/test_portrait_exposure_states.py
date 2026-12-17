import unittest
from unittest.mock import patch

import cv2
import numpy as np

import portrait_exposure_endpoints as ends
import portrait_exposure_select as selection
import portrait_exposure_states as states
import portrait_exposure_transfer_detail as detail
import portrait_full_candidates as cli


class TemporalTests(unittest.TestCase):
    def setUp(self):
        self.raw = np.full((512, 512, 3), 120, np.uint8)
        cv2.circle(self.raw, (182, 240), 25, (28, 70, 100), -1)
        self.change = np.zeros((4, 192, 192), np.float32)

    def test_reverses_whole_sequence_without_exchanging_regions(self):
        series = np.zeros_like(self.change)
        series[:, 75:115, 66:95] = np.arange(4)[:, None, None]
        series[:, 125:151, 95:118] = np.arange(4)[::-1, None, None]
        views = np.stack((series, series[::-1], series[::-1], series))
        actual = states.orient(views)
        for a in actual:
            np.testing.assert_array_equal(a, series)

    def test_invariant_to_reversal_of_nonanchor_view(self):
        x = np.random.default_rng(3).normal(size=(4, 4, 192, 192)).astype('f')
        before = states.orient(x)
        x[2] = x[2, ::-1].copy()
        np.testing.assert_array_equal(states.orient(x), before)

    def test_undo_mirror_and_transpose_before_consensus(self):
        def echo(x):
            return np.stack([x]*4)
        self.assertLess(np.abs(states.states(self.raw, echo)).max(), .0001)

    def test_shape_and_nonfinite_checks(self):
        with self.assertRaises(ValueError):
            states.states(self.raw, lambda _: np.zeros((4, 192, 191)))
        with self.assertRaises(ValueError):
            states.orient(np.full((4, 4, 192, 192), np.nan))
        with self.assertRaises(ValueError):
            list(states.render(self.raw, self.change, spread=5.))
        with self.assertRaises(ValueError):
            list(states.render(self.raw, self.change+np.inf))
        with self.assertRaises(ValueError):
            states.runner('unused', 'BAD')

    def test_zero_gain_and_spread_reproduce_input(self):
        self.change[2, 12:28] = 5.
        for pic in states.render(self.raw, self.change, gain=0., spread=0.):
            np.testing.assert_array_equal(pic, self.raw)

    def test_identifiable_center_and_zero_mean_motion(self):
        self.change[:] = np.array([-9., -3., 3., 9.])[:, None, None]
        images = list(states.render(self.raw, self.change, gain=0.))
        np.testing.assert_array_equal(np.mean(images, axis=0), self.raw)
        self.assertEqual([int(p[40, 40, 0]) for p in images], [111, 117, 123, 129])

    def test_spatial_detail_transfer_does_not_change_border(self):
        prior = self.raw.copy()
        prior[:40] = 248
        out = detail.transfer(self.raw, prior)
        np.testing.assert_array_equal(out[:30], self.raw[:30])

    def test_estimates_use_one_common_prior(self):
        calls = []

        def encode(p):
            calls.append(p)
            return (p,)

        result = selection.options(self.raw, self.change, encode, lambda x: x[0])
        self.assertEqual(len(calls), 1)
        self.assertEqual(set(result), {5, 6, 10, 11, 12, 13})
        self.assertTrue(all(a.dtype == np.uint8 for a in result.values()))

    def test_grid_and_uniform_abstention(self):
        for raw in (np.full_like(self.raw, 80), np.indices(self.raw.shape).sum(0).astype('B') % 2 * 255):
            pics = {i: raw.copy() for i in (5, 6, 10, 11, 12, 13)}
            self.assertEqual(selection.choose(raw, pics, None), [])

    def test_duplicate_views_suppressed_even_when_landmarks_disagree(self):
        scores = dict(pre_detail=3., mid=.96, correlation=.98, noise=.6)
        choices = {j: (j, self.raw.copy(), scores) for j in (10, 11, 12, 13)}
        with patch.object(selection, 'inspect', return_value=choices), \
                patch('portrait_screen_atlas.difference_test', return_value=lambda *_: True):
            self.assertEqual(len(selection.choose(self.raw, {}, None)), 1)
            base = [(20, self.raw, {})]
            self.assertEqual(selection.choose(self.raw, {}, None, base), base)

    def test_invalid_existing_set_or_conflict(self):
        with self.assertRaises(ValueError):
            selection.inspect(self.raw, {})
        with self.assertRaises(ValueError):
            selection.choose(self.raw, {}, None, [(20, self.raw, {})]*2)
        with self.assertRaises(ValueError):
            selection.choose(self.raw, {10: self.raw}, None, [(10, self.raw, {})])

    def test_no_motion_only_without_model(self):
        with self.assertRaises(ValueError):
            cli.predict(self.raw, None, None, motion_only=True)

    def test_full_set_never_decoded_again(self):
        items = [(j, self.raw, {}) for j in range(20, 24)]
        self.assertEqual(ends.supplement(self.raw, self.change, None, None, None, items), items)

    def test_no_grid_input_alias_mutation(self):
        raw = np.zeros_like(self.raw)
        raw[:, ::2] = 255
        original = raw.copy()
        smoothed = ends.input_view(raw)
        self.assertLess(smoothed.std(), raw.std())
        np.testing.assert_array_equal(raw, original)

    def test_two_ends_use_separate_decodes_and_restore_coordinates(self):
        self.change[0] = -10.
        self.change[-1] = 10.
        inputs = []

        def encode(p):
            inputs.append(p)
            return (p,)

        with patch.object(ends.anchor, 'anchor', side_effect=lambda p, q: q):
            first, last = ends.endpoints(self.raw, self.change, encode, lambda v: v[0])
        self.assertEqual(len(inputs), 2)
        self.assertGreater(last.mean(), first.mean())
        for image in (first, last):
            self.assertLess(image[240, 182, 0], image[240, 327, 0])

    def test_fusion_constant_regions_and_no_input_mutation(self):
        from portrait_exposure_fusion import fuse
        raw = np.full_like(self.raw, 92)
        other = np.full_like(raw, 146)
        before = raw.copy()
        fused = fuse(raw, other, other)
        np.testing.assert_array_equal(fused, before)
        np.testing.assert_array_equal(raw, before)

    def test_fusion_never_removes_distinct_alternatives(self):
        from portrait_exposure_fusion import revise
        for ids in ((), (10,), (11, 12)):
            items = [(i, self.raw, {}) for i in ids]
            self.assertEqual(revise(self.raw, None, None, None, items), items)

    def test_fusion_enforces_contrast_and_support(self):
        from portrait_exposure_fusion import revise
        m = dict(detail=3., pre_detail=3., correlation=.97, mean=.98, noise=.7, min=.96, mid=.92)
        existing = [(11, self.raw, m)]
        for update, expected in [({}, 14), ({'detail': 1.9}, 11), ({'min': .3}, 11),
                                 ({'noise': 3.}, 11), ({'correlation': .92}, 11)]:
            with patch('portrait_full_anchor.measurements', return_value={14: dict(m, **update)}), \
                    patch('portrait_exposure_fusion.fuse', return_value=self.raw):
                selected = revise(self.raw, None, None, None, existing)
                self.assertEqual(selected[0][0], expected)

    def test_motion_uses_cpu_on_runtime_failure(self):
        with patch.object(cli.style, 'split_runner', return_value=(None, None, [['CPU'], ['CPU']])), \
                patch.object(cli.opening, 'runner', return_value=None), \
                patch.object(cli, 'motion', side_effect=[RuntimeError('GPU'), ([], ['CPU'])]) as m:
            rows, hw = cli.predict(self.raw, None, None, motion_model='model', motion_only=True)
        self.assertEqual([call.args[2] for call in m.call_args_list], ['GPU', 'CPU'])
        self.assertEqual(rows, [])
        self.assertEqual(hw, [['CPU']]*3)
