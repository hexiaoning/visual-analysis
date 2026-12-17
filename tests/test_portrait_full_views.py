import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import cv2
import numpy as np

import portrait_full_anchor as anchor
import portrait_full_candidates as cli
import portrait_full_difference as difference
import portrait_full_views as views
import portrait_phase_detail as detail


def identity(tensors):
    return tensors[0]


def records():
    return {i: dict(mean=.97, min=.91, pre_detail=4., correlation=.96, mid=.88, noise=1., detail=4.)
            for i in range(20, 25)}


class FullViewsTests(unittest.TestCase):
    def setUp(self):
        self.raw = np.full((512, 512, 3), 124, np.uint8)
        cv2.circle(self.raw, (163, 240), 19, (48, 73, 84), -1)
        self.pics = {i: self.raw.copy() for i in range(20, 25)}

    def test_unfiltered_input_and_inverted_view_coordinates(self):
        saved = self.raw.copy()
        out = list(views.proposals(self.raw, lambda x: (x,), identity))
        self.assertEqual(len(out), 4)
        np.testing.assert_array_equal(out[0], saved)
        np.testing.assert_array_equal(self.raw, saved)
        for p in out:
            self.assertLess(p[240, 163, 0], p[240, 350, 0]-20)
            self.assertEqual(p.dtype, np.uint8)

    def test_views_do_not_alias_decoder_buffer(self):
        scratch = self.raw.copy()

        def decode(values):
            np.copyto(scratch, values[0])
            return scratch

        result = list(views.proposals(self.raw, lambda x: (x,), decode))
        scratch[:] = 0
        np.testing.assert_array_equal(result[0], self.raw)

    def test_invalid_sizes_and_inputs(self):
        with self.assertRaises(ValueError):
            list(views.proposals(self.raw[:32], lambda x: (x,), identity))
        with self.assertRaises(ValueError):
            anchor.pool(self.raw, [self.raw]*3)
        with self.assertRaises(ValueError):
            anchor.pool(self.raw, [self.raw]*3+[self.raw.astype(float)])
        with self.assertRaises(ValueError):
            anchor.select(self.pics, {}, None)

    def test_conservative_view_matches_one_decode(self):
        out = anchor.pool(self.raw, [self.raw]*4)
        ref, _ = detail.recover(self.raw, lambda x: (x,), identity)
        np.testing.assert_array_equal(out[20], ref)
        for p in out.values():
            np.testing.assert_array_equal(p[:48], self.raw[:48])
            np.testing.assert_array_equal(p[:, :40], self.raw[:, :40])

    def test_filter_respects_relative_sharpness_and_camera(self):
        m = records()[20]
        self.assertTrue(anchor.eligible(20, dict(m, pre_detail=9.), 10.))
        self.assertFalse(anchor.eligible(20, dict(m, pre_detail=2.), 4.))
        self.assertFalse(anchor.eligible(20, dict(m, noise=3.), 4.))
        for key in ['mid', 'min', 'correlation', 'mean', 'pre_detail']:
            self.assertFalse(anchor.eligible(22, dict(m, **{key: .3}), 4.))

    def test_distinct_regions_require_two_scales(self):
        fine = dict(left=.45, right=.56, nose=.2, mouth=.2)
        broad = dict(left=.1, right=.18, nose=.24, mouth=.12)
        self.assertFalse(difference.substantial(fine, broad))
        self.assertTrue(difference.substantial(fine, dict(broad, left=.20)))
        with self.assertRaises(ValueError):
            difference.substantial(fine, {})

    def test_duplicates_suppressed_even_if_landmarks_disagree(self):
        with patch('portrait_screen_atlas.difference_test', return_value=lambda *args: True):
            rows = anchor.select(self.pics, records(), None)
        self.assertEqual([i for i, _, _ in rows], [20])

    def test_only_mutually_distinct_views_are_returned(self):
        for i, p in self.pics.items():
            p[:] = 120+10*(i-20)
        changes = {(20, 21), (21, 22), (21, 23), (22, 23)}
        with patch('portrait_screen_atlas.difference_test', return_value=lambda i, j: (i, j) in changes):
            rows = anchor.select(self.pics, records(), None)
        self.assertEqual({i for i, _, _ in rows}, {21, 22, 23})

    def test_flat_input_does_not_invent_a_candidate(self):
        raw = np.full_like(self.raw, 117)
        ps = {i: raw for i in self.pics}
        self.assertEqual(anchor.select(ps, anchor.measurements(raw, ps), None), [])

    def test_gpu_failure_retries_cpu_and_keeps_generation_local(self):
        paths = []

        def runner(path, device, **kwargs):
            paths.append(device)
            if device == 'GPU':
                raise RuntimeError('mock failure')
            return lambda x: (x,), identity, [['CPU'], ['CPU']]

        with patch.object(cli.style, 'split_runner', side_effect=runner), \
                patch.object(cli.opening, 'runner', return_value=None), \
                patch.object(cli.anchor, 'select', return_value=[]):
            rows, devices = cli.predict(self.raw, None, None)
        self.assertEqual(paths, ['GPU', 'CPU'])
        self.assertEqual(devices, [['CPU'], ['CPU']])
        self.assertEqual(rows, [])

    def test_export_no_overwrite_and_no_probabilities(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'输出'
            cli.export(path, self.raw, [(20, self.raw, records()[20])], [['CPU']])
            m = json.loads((path/'results.json').read_text('utf8'))
            self.assertEqual(m['hypotheses'][0]['index'], 20)
            self.assertNotIn('probability', m['hypotheses'][0])
            for name in ['candidate-20.png', 'input.png', 'replay-20.png']:
                self.assertTrue((path/name).exists())
            with self.assertRaises(FileExistsError):
                cli.export(path, self.raw, [], [])

    def test_shadow_branch_needs_dark_eyes_and_dark_face(self):
        self.assertFalse(cli.shadows.dark(self.raw))
        eyes_only = self.raw.copy()
        eyes_only[200:264] = 30
        self.assertFalse(cli.shadows.dark(eyes_only))
        self.assertTrue(cli.shadows.dark(self.raw//3))

    def test_shadow_exposures_lift_dark_eyes_and_undo_flip(self):
        raw = self.raw//4
        images = list(cli.shadows.generate(raw, lambda x: (x,), identity))
        self.assertEqual(len(images), 2)
        for p in images:
            self.assertGreater(int(p[240, 163, 0]), int(raw[240, 163, 0]))
            self.assertLess(p[240, 163, 0], p[240, 350, 0])

    def test_partial_shadow_pair_rejected(self):
        with self.assertRaises(ValueError):
            anchor.select({**self.pics, 25: self.raw}, {**records(), 25: records()[20]}, None)

    def test_shadow_alternative_still_needs_replay_support(self):
        rec = records()
        for i in (25, 26):
            self.pics[i] = self.raw.copy()
            rec[i] = dict(rec[20], correlation=.56)
        self.assertEqual([j for j, _, _ in anchor.select(self.pics, rec, None)], [20])

    def test_retain_conservative_view_when_other_edges_are_very_strong(self):
        self.assertTrue(anchor.eligible(20, dict(records()[20], pre_detail=5.), 7.))
        self.assertFalse(anchor.eligible(20, dict(records()[20], pre_detail=2.2), 3.5))

    def test_already_valid_crop_is_unchanged(self):
        with patch.object(cli.shared, 'align_screen', return_value=(self.raw, {})), \
                patch.object(cli.shared, 'face_confirmed', return_value=True):
            self.assertIs(cli.aligned(self.raw, None), self.raw)

    def test_retry_uses_original_pixels_and_correct_coordinate_origin(self):
        info = dict(source_to_face=np.eye(2, 3), detection_size=[512, 512])

        def detect(view):
            s = 512/view.shape[0]
            self.assertEqual(view.shape[0], 128)
            return None, dict(source_to_face=[[s, 0., .5*(s-1.)], [0., s, .5*(s-1.)]])

        with patch.object(cli.shared, 'align_screen', return_value=(self.raw, info)), \
                patch.object(cli.shared, 'face_confirmed', side_effect=[False, True]):
            np.testing.assert_array_equal(cli.aligned(self.raw, detect), self.raw)

    def test_retry_cannot_select_another_face(self):
        info = dict(source_to_face=np.eye(2, 3))

        def unrelated(view):
            s = 512/view.shape[0]
            return None, dict(source_to_face=[[s, 0., 110.], [0., s, .5*(s-1.)]])

        with patch.object(cli.shared, 'align_screen', return_value=(self.raw, info)), \
                patch.object(cli.shared, 'face_confirmed', side_effect=[False, True]) as check:
            with self.assertRaisesRegex(ValueError, 'Unconfirmed'):
                cli.aligned(self.raw, unrelated)
            self.assertEqual(check.call_count, 1)

    def test_fallback_does_not_relax_confirmation(self):
        info = dict(source_to_face=np.eye(2, 3))

        def detector(view):
            s = 512/view.shape[0]
            return None, dict(source_to_face=[[s, 0., 0.], [0., s, 0.]])

        with patch.object(cli.shared, 'align_screen', return_value=(self.raw, info)), \
                patch.object(cli.shared, 'face_confirmed', return_value=False):
            with self.assertRaisesRegex(ValueError, 'Unconfirmed'):
                cli.aligned(self.raw, detector)
