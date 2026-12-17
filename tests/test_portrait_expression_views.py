import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np

import portrait_expression_views as views
import portrait_full_candidates as full


class ExpressionTests(unittest.TestCase):
    def setUp(self):
        self.face = np.random.default_rng(14).integers(20, 210, (512, 512, 3), dtype=np.uint8)
        self.alt = self.face[::-1].copy()
        self.zero = np.zeros((2, 3))
        self.open = np.array([[0., 0., 8.], [0., 0., 7.]])
        self.record = dict(mean=.93, min=.78, mid=.83, correlation=.92, pre_detail=3., detail=2.6, noise=.8)
        self.rows = [(82, self.face, self.record)]
        self.proposals = [(186, self.alt)]

    def run_selection(self, heights, distinct=True, record=None, rows=None):
        with patch.object(views.anchor, 'measurements', return_value={186: record or self.record.copy()}), \
                patch.object(views.opening, 'measure', side_effect=heights), \
                patch.object(views, 'different', return_value=distinct):
            return views.select(self.face, self.rows if rows is None else rows, self.proposals, None)

    def test_reversible_crop(self):
        for i, src, m in views.conditions(self.face):
            self.assertEqual(src.shape, self.face.shape)
            self.assertEqual(src.dtype, np.uint8)
            self.assertEqual(np.linalg.det(m[:, :2]) < 0., i == 184)
            box = np.float32([[[110., 135.], [306., 421.]]])
            restored = cv2.transform(cv2.transform(box, m), cv2.invertAffineTransform(m))
            np.testing.assert_allclose(restored, box, atol=.0001)

    def test_uniform_and_bad_inputs(self):
        for _, pic, _ in views.conditions(np.zeros_like(self.face)):
            self.assertEqual(pic.std(), 0.)
        with self.assertRaises(ValueError):
            list(views.conditions(self.face[:, :5]))
        with self.assertRaises(ValueError):
            views.render(self.face, self.alt.astype('f'), False)

    def test_both_scales_and_multiple_regions(self):
        for signature in [self.zero, None, self.open*np.array([[1.], [-1.]])]:
            self.assertEqual(self.run_selection([signature, self.zero]), self.rows)
        self.assertEqual(self.run_selection([self.open, self.zero], distinct=False), self.rows)
        rows = self.run_selection([self.open, self.zero])
        self.assertEqual([r[0] for r in rows], [82, 186])
        self.assertEqual(rows[1][2]['changes'], {82: 'mouth'})
        self.assertIs(rows[0], self.rows[0])
        self.assertNotIn('changes', self.record)

    def test_needs_change_against_every_previous_view(self):
        pairs = self.rows+[(83, self.face.copy(), self.record)]
        self.assertEqual(self.run_selection([self.open, self.zero, self.open], rows=pairs), pairs)

    def test_unsupported_or_soft_is_rejected_before_landmarks(self):
        for bad in [dict(detail=1.), dict(correlation=.75), dict(min=.62), dict(noise=3.)]:
            self.assertEqual(self.run_selection([], record=dict(self.record, **bad)), self.rows)

    def test_abstention_and_full_set(self):
        self.assertFalse(self.run_selection([None], rows=[]))
        self.assertEqual(self.run_selection([self.open], rows=[])[0][2]['changes'], {})
        rows = [(j, self.face, self.record) for j in range(4)]
        self.assertIs(views.supplement(self.face, rows, None, None, None), rows)

    def test_same_image_is_not_a_second_expression(self):
        self.assertIsNone(views.contrast(self.face, self.open, self.face.copy(), self.zero))

    def test_flag_and_gpu_failure(self):
        with self.assertRaises(ValueError):
            full.predict(self.face, 'gf', 'lm', expression_views=True)
        with patch.object(full.style, 'split_runner', side_effect=[RuntimeError(), (1, 2, 'CPU')]) as load, \
                patch.object(full.opening, 'runner', return_value=3), \
                patch.object(views.sharp, 'proposals', return_value={}), \
                patch.object(views.sharp, 'select', return_value=self.rows), \
                patch.object(views, 'supplement', return_value=self.rows) as more:
            _, hw = full.predict(self.face, 'gf', 'lm', sharp_portraits=True, expression_views=True)
            self.assertEqual(hw, 'CPU')
            self.assertEqual([c.args[1] for c in load.call_args_list], ['GPU', 'CPU'])
            more.assert_called_once_with(self.face, self.rows, 1, 2, 3)

    def test_export_replays_and_aperture_evidence(self):
        rows = self.run_selection([self.open, self.zero])
        with TemporaryDirectory() as temp:
            path = Path(temp)/'out'
            full.export(path, self.face, rows, ['CPU'])
            meta = json.loads((path/'results.json').read_text('utf8'))
            original, extra = meta['hypotheses']
            self.assertNotIn('changes', original)
            self.assertEqual(extra['changes'], {'82': 'mouth'})
            self.assertEqual(extra['opening_heights'], self.open.tolist())
            self.assertTrue((path/'replay-186.png').is_file())
