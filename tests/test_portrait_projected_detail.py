import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np

import portrait_full_candidates as cli
import portrait_projected_detail as projection
import portrait_shutter_path as shutter


class ProjectedDetailTests(unittest.TestCase):
    def setUp(self):
        self.face = np.full((512, 512, 3), 128, np.uint8)
        self.rows = [(2, self.face, {})]

    def test_preserve_brightness_and_reflect_boundary(self):
        z = np.zeros((512, 512), np.float32)
        dx = z.copy()
        dx[180, 0] = 1.
        change = projection._solve(z, dx, 2.)
        self.assertLess(abs(float(change.sum())), 1.e-5)
        self.assertLess(abs(float(change[180, -1])), 1.e-5)
        self.assertLess(change[180, 0], 0.)
        self.assertGreater(change[180, 1], 0.)

    def test_constant_prior_cannot_color_flat_input(self):
        for strong in (False, True):
            out = projection.project(self.face, self.face+40, strong=strong)
            np.testing.assert_array_equal(out, self.face)
        with self.assertRaises(ValueError):
            projection.project(self.face, self.face[:100], strong=True)

    def test_no_candidates_or_sufficient_texture_avoid_decoding(self):
        infer = Mock()
        self.assertEqual(projection.revise(self.face, [], infer), [])
        noise = np.random.default_rng(1).integers(0, 255, self.face.shape, dtype=np.uint8)
        rows = [(2, noise, {})]
        self.assertEqual(projection.revise(noise, rows, infer), rows)
        infer.assert_not_called()

    def test_unchanged_prior_cannot_add_a_candidate(self):
        with patch.object(projection, '_updated', return_value=None):
            out = projection.revise(self.face, self.rows, lambda photo: photo)
        self.assertIs(out[0], self.rows[0])

    def test_reverse_duplicate_check_and_original_order(self):
        rows = self.rows+[(130, self.face+1, {})]
        with patch.object(projection.detail, 'different', side_effect=[True, False, True, True]), \
                patch.object(projection, '_updated', return_value=(self.face+4, {'projection': 'fine'})):
            out = projection.revise(self.face, rows, lambda photo: photo)
        self.assertEqual([i for i, _, _ in out], [2, 130])
        self.assertIs(out[0], rows[0])
        self.assertEqual(out[1][2]['projection'], 'fine')
        self.assertEqual(rows[1][2], {})

    def test_cpu_fallback_and_missing_model(self):
        with self.assertRaises(ValueError):
            shutter.resolve(self.face, 'm', project_detail=True)
        with patch('portrait_style_feedback.split_runner', side_effect=[
                RuntimeError('device'), (None, None, ['CPU'])]) as load, \
                patch.object(projection, 'revise', return_value=self.rows):
            result, devices = projection.enhance(self.face, self.rows, 'm', ['GPU'])
        self.assertEqual(devices, [['GPU'], ['CPU']])
        self.assertEqual([call.args[1] for call in load.call_args_list], ['GPU', 'CPU'])
        self.assertEqual(result, self.rows)

    def test_export_keeps_guide_separate_from_revised_replay(self):
        record = dict(mean=.9, min=.8, correlation=.93, detail=2., noise=.4,
                      guide=self.face, projection='edge', guide_match=.99,
                      exposure=self.face, endpoint=0, moving_mean=.9, moving_regions={},
                      joint_regions={}, shifts={}, projected_regions={'left': .91})
        with TemporaryDirectory() as folder:
            root = Path(folder)/'study'
            cli.export(root, self.face, [(130, self.face+12, record)], ['CPU'])
            rows = json.loads((root/'results.json').read_text('utf8'))['hypotheses']
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]['motion_basis'], rows[0]['guide'])
            self.assertEqual(rows[0]['projected_regions']['left'], .91)
            np.testing.assert_array_equal(cv2.imread(str(root/rows[0]['guide'])), self.face)
            np.testing.assert_array_equal(cv2.imread(str(root/'candidate-130.png')), self.face+12)
