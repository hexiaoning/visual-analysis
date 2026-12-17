import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

import portrait_full_candidates as full
import portrait_shutter_detail as detail
import portrait_shutter_path as path


class EndpointTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        noise = np.random.default_rng(666).integers(0, 256, (512, 512, 3), np.uint8)
        cls.raw = cv2.GaussianBlur(noise, (11, 11), 2.)
        cls.pics = [np.roll(cls.raw, i, axis=1) for i in (-6, -2, 2, 6)]

    def test_reject_global_translation(self):
        self.assertFalse(detail.different(self.raw, self.raw))
        for other in self.pics:
            self.assertFalse(detail.different(self.raw, other))

    def test_shift_verified_on_second_scale(self):
        _, moves = path.support(self.raw, self.pics)
        values = detail.displaced_similarity(self.raw, self.pics[0], moves[0])
        self.assertGreater(min(values.values()), .99)
        wrong = detail.displaced_similarity(self.raw, self.pics[0], moves[3])
        self.assertLess(max(wrong.values()), .5)

    def test_preserve_constant(self):
        flat = np.full_like(self.raw, 129)
        self.assertTrue(np.array_equal(detail.finish(flat, flat), flat))
        self.assertTrue(np.array_equal(detail.recover(flat, flat), flat))
        with self.assertRaises(ValueError):
            detail.recover(flat, flat[1:])

    def test_abstention_and_no_repeat(self):
        def fail(_):
            self.fail('Unnecessary decoder call')
        self.assertEqual(detail.supplement(self.raw, self.pics, [], fail), [])
        rows = [(2, self.raw, {})]
        with patch.object(detail, 'different', return_value=False):
            self.assertEqual(detail.supplement(self.raw, self.pics, rows, fail), rows)
        with self.assertRaises(ValueError):
            detail.supplement(self.raw, self.pics[:3], rows, fail)

    def test_post_transfer_gate(self):
        rows = [(2, self.raw, {})]
        with patch.object(detail, 'different', side_effect=[True, False, False]), \
                patch.object(detail, 'assess', return_value={'moving_mean': .91}):
            self.assertEqual(detail.supplement(self.raw, self.pics, rows, lambda p: p), rows)

    def test_joint_replay_export(self):
        m = dict(mean=.9, min=.8, correlation=.7, detail=2., noise=.4, moving_mean=.96,
                 endpoint=0, shifts={}, moving_regions={}, joint_regions={}, exposure=self.raw)
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder)/'result'
            full.export(output, self.raw, [(40, self.pics[0], m)], ['CPU'])
            saved = json.loads((output/'results.json').read_bytes())['hypotheses'][0]
            self.assertEqual(saved['moving_agreement'], .96)
            self.assertEqual(saved['replay_correlation'], .7)
            decoded = cv2.imdecode(np.frombuffer((output/'exposure-40.png').read_bytes(), np.uint8), 1)
            self.assertTrue(np.array_equal(decoded, self.raw))

    def test_gpu_decoder_runtime_failure_falls_back(self):
        with patch('portrait_exposure_states.runner', side_effect=[(None, ['GPU']), (None, ['CPU'])]), \
                patch.object(path, 'proposals', return_value=self.pics), \
                patch.object(path, 'select', return_value=[(2, self.raw, {})]), \
                patch.object(detail, 'supplement', side_effect=[RuntimeError('GPU'), []]):
            rows, devices = path.predict(self.raw, 'model', detail_model='face')
            self.assertEqual(rows, [])
            self.assertEqual(devices, ['CPU'])
