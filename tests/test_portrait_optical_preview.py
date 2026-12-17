import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np

import portrait_optical_preview as optical
import portrait_shutter_path as shutter
from portrait_full_candidates import export


class OpticalPreviewTests(unittest.TestCase):
    def setUp(self):
        self.raw = np.random.default_rng(10).integers(50, 200, (512, 512, 3), dtype=np.uint8)
        self.rows = [(2, self.raw, dict(condition='local-shutter', pre_detail=2.))]
        self.record = dict(mean=.97, min=.93, mid=.94, correlation=.98,
                           pre_detail=2.7, noise=.7, detail=2.1)

    def test_response_and_orientation(self):
        source = optical.spectrum(self.raw)
        h = optical.response((608, 608), (45, 5., 2.))
        self.assertEqual(h[0, 0], 1.)
        self.assertFalse((h > 1.).any())
        self.assertLess(h[12, 12], h[-12, 12])
        blurred = optical.pixels(source*h[..., None])
        self.assertEqual(optical.estimate(blurred, self.raw), (45, 5., 2.))
        np.testing.assert_array_equal(optical.pixels(source), self.raw)

    def test_window_and_replay_after_clipping(self):
        prior = np.flip(self.raw, axis=1).copy()
        photo, replay, params = optical.propose(self.raw, self.raw, prior)
        self.assertFalse(np.array_equal(photo, self.raw))
        np.testing.assert_array_equal(photo[:110], self.raw[:110])
        expected = optical.pixels(optical.spectrum(photo)*optical.response((608, 608), params)[..., None])
        np.testing.assert_array_equal(replay, expected)
        with self.assertRaises(ValueError):
            optical.propose(self.raw, self.raw, self.raw[1:])

    def test_degenerate_image_abstains(self):
        blank = np.full_like(self.raw, 45)
        self.assertIs(optical.revise(blank, [(2, blank, {'pre_detail': 1.})], 0, blank)[0][1], blank)

    def test_default_and_missing_models(self):
        with patch.object(shutter, 'predict', return_value=(self.rows, 'hw')), patch.object(optical, 'expand', return_value=(self.rows, 'hw')) as apply:
            self.assertEqual(shutter.resolve(self.raw, 'unused'), (self.rows, 'hw'))
            apply.assert_not_called()
            for args in ({'detail_model': 'gf'}, {'local_model': 'local'}):
                with self.assertRaises(ValueError):
                    shutter.resolve(self.raw, 'unused', optical_preview=True, **args)
            with patch('portrait_local_shutter.expand', return_value=(self.rows, 'hw')):
                shutter.resolve(self.raw, 'unused', optical_preview=True, local_model='local', detail_model='gf')
            apply.assert_called_once()

    def test_skip_unrelated_rows(self):
        with patch.object(optical.recovery, 'runner') as runner:
            for rows in ([], [(2, self.raw, {})], [(60, self.raw, self.rows[0][2])]):
                self.assertIs(optical.expand(self.raw, rows, 'unused', 'hw')[0], rows)
            runner.assert_not_called()

    def test_fallback_and_input(self):
        infer = Mock(return_value=self.raw)
        with patch.object(optical.recovery, 'runner', side_effect=[RuntimeError(), (infer, 'CPU')]) as load, \
                patch.object(optical, 'revise', return_value=self.rows):
            _, hw = optical.expand(self.raw, self.rows, 'gf', 'first')
            self.assertEqual(hw, ['first', 'CPU'])
            self.assertEqual([c.args[1] for c in load.call_args_list], ['GPU', 'CPU'])
            np.testing.assert_array_equal(infer.call_args.args[0], optical.recovery.prepare(self.raw))

    def test_cpu_error_propagates(self):
        with patch.object(optical.recovery, 'runner', side_effect=RuntimeError()) as load:
            with self.assertRaises(RuntimeError):
                optical.expand(self.raw, self.rows, 'gf', 'first', cpu=True)
            load.assert_called_once_with('gf', 'CPU')

    def test_duplicate_and_weak_support_do_not_replace(self):
        rows = self.rows+[(60, self.raw, {})]
        result = (self.raw, self.raw, (0, 3., 2.))
        with patch.object(optical, 'propose', return_value=result), \
                patch.object(optical.anchor, 'measurements', return_value={2: self.record}), \
                patch.object(optical.detail, 'different', side_effect=[True, False]) as different:
            self.assertIs(optical.revise(self.raw, rows, 0, self.raw), rows)
            self.assertEqual(different.call_count, 2)
            for key, val in [('noise', 2.), ('mid', .6), ('pre_detail', 2.), ('mean', .8)]:
                with patch.dict(self.record, {key: val}):
                    self.assertIs(optical.revise(self.raw, self.rows, 0, self.raw), self.rows)

    def test_export_only_one_candidate_with_separate_replays(self):
        result = (self.raw, self.raw, (30, 5., 2.))
        with patch.object(optical, 'propose', return_value=result), \
                patch.object(optical.anchor, 'measurements', return_value={2: self.record}):
            rows = optical.revise(self.raw, self.rows, 0, self.raw)
        self.assertEqual(len(rows), 1)
        self.assertEqual(self.rows[0][2]['condition'], 'local-shutter')
        with TemporaryDirectory() as temp:
            path = Path(temp)/'out'
            export(path, self.raw, rows, 'CPU')
            item, = json.loads((path/'results.json').read_text('utf8'))['hypotheses']
            self.assertEqual(item['optics']['angle_degrees'], 30)
            self.assertTrue((path/'replay-2.png').exists())
            np.testing.assert_array_equal(cv2.imread(str(path/item['optics']['replay'])), self.raw)
