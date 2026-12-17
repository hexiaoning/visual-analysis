import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import cv2
import numpy as np

import portrait_full_candidates as full
import portrait_shutter_path as shutter
import portrait_shutter_recovery as recovery


class RecoveryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.flat = np.full((512, 512, 3), 90, np.uint8)
        grid = np.random.default_rng(667).integers(0, 256, cls.flat.shape, np.uint8)
        cls.pic = cv2.GaussianBlur(grid, (9, 9), 1.5)
        cls.record = dict(correlation=.97, mid=.92, pre_detail=2., detail=2., noise=.6,
                          mean=.97, min=.9)

    def test_flat_and_unverified_input(self):
        self.assertIsNone(recovery.uncertainty(self.flat, self.flat, self.record))
        self.assertIsNone(recovery.uncertainty(self.flat, self.pic, dict(self.record, mid=.99)))
        self.assertIsNone(recovery.uncertainty(self.flat, self.pic, dict(self.record, correlation=.74)))
        self.assertIsNotNone(recovery.uncertainty(self.flat, self.pic, self.record))

    def test_preparation(self):
        with self.assertRaises(ValueError):
            recovery.prepare(self.pic[2:])
        self.assertTrue(np.isfinite(recovery.prepare(self.flat)).all())
        self.assertEqual(recovery.prepare(self.pic).shape, self.pic.shape)

    def test_excess_texture_limit(self):
        with patch.object(recovery, 'transfer', return_value=self.pic):
            _, mode = recovery.constrained(self.flat, self.pic, 1., .12)
            self.assertEqual(mode, 'fine')
        with patch.object(recovery, 'transfer', return_value=self.flat):
            image, mode = recovery.constrained(self.flat, self.pic, 1., 1.)
            self.assertEqual(mode, 'registered')
            self.assertIs(image, self.flat)

    def test_skip_unsupported_or_already_stable(self):
        for rows in ([], [(1, self.pic, {})], [(2, self.flat, self.record)]):
            with patch.object(recovery, 'runner') as runner:
                result = recovery.recover(self.flat, rows, 'path', ['CPU'])
                runner.assert_not_called()
                self.assertIs(rows, result[0])

    def test_keep_previous_when_pair_collapses(self):
        rows = [(2, self.pic, self.record), (40, self.flat, {})]
        with patch.object(recovery, 'constrained', return_value=(self.flat, 'fine')), \
                patch.object(recovery.anchor, 'measurements', return_value={2: self.record}):
            got = recovery.revise(self.flat, rows, lambda x: x)
        self.assertIs(got[0][1], self.pic)

    def test_weak_structure_rejected(self):
        rows = [(2, self.pic, self.record)]
        with patch.object(recovery, 'constrained', return_value=(self.flat, 'fine')), \
                patch.object(recovery.anchor, 'measurements', return_value={2: dict(self.record, min=.6)}):
            got = recovery.revise(self.flat, rows, lambda x: x)
        self.assertIs(got[0][1], self.pic)

    def test_cpu_fallback_and_export(self):
        rows = [(2, self.pic, self.record)]
        with patch.object(shutter, 'predict', return_value=(rows, ['CPU'])), \
                patch.object(recovery, 'runner', side_effect=[RuntimeError(), (lambda x: x, ['CPU'])]), \
                patch.object(recovery, 'constrained', return_value=(self.pic, 'fine')), \
                patch.object(recovery.anchor, 'measurements', return_value={2: dict(self.record)}):
            result, hardware = shutter.resolve(self.flat, 'm', recovery_model='pcflow')
        self.assertEqual(hardware, [['CPU'], ['CPU']])
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder)/'out'
            full.export(out, self.flat, result, hardware)
            entry = json.loads((out/'results.json').read_bytes())['hypotheses'][0]
            self.assertEqual(entry['detail_source'], 'fine')
            self.assertGreater(entry['motion_change'], .5)

    def test_abstention_preserves_screen_fallback(self):
        fallback = Mock(return_value=([1], ['GPU']))
        with patch.object(shutter, 'predict', return_value=([], ['CPU'])), \
                patch.object(recovery, 'runner') as runner:
            out, _ = shutter.resolve(self.flat, 'm', fallback, recovery_model='pcflow')
            self.assertEqual(out, [1])
            runner.assert_not_called()
