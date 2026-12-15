import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import cv2
import numpy as np

import portrait_layer_appearance as appearance
import portrait_sampling_layers as layers


class RegisteredAppearanceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(20571)
        raw = rng.integers(0, 256, size=(512, 512, 3), dtype=np.uint8)
        cls.raw = cv2.GaussianBlur(raw, (0, 0), 1.5)
        cls.grids = [[128., 0., 0., 0.], [160., 0., 0., 0.]]

    def test_compensates_camera_rotation_and_translation(self):
        angle = 7.
        matrix = cv2.getRotationMatrix2D((255.5, 255.5), angle, 1.)
        matrix[:, 2] += (3., -1.)
        other = cv2.warpAffine(self.raw, matrix, (512, 512))
        grid = [160.*np.cos(np.radians(angle)), -160.*np.sin(np.radians(angle)), 0., 0.]
        indices, stats = appearance.representatives((self.raw, other), (self.grids[0], grid))
        self.assertEqual(indices, (1,))
        self.assertGreater(stats['overall'], .9)
        self.assertEqual(appearance.representatives((other, self.raw), (grid, self.grids[0]))[0], (0,))

    def test_change_in_just_one_eye_prevents_merge(self):
        other = self.raw.copy()
        other[207:273, 146:240] = 255-other[207:273, 146:240]
        indices, stats = appearance.representatives((self.raw, other), self.grids)
        self.assertGreater(stats['overall'], .75)
        self.assertLess(stats['regions']['left'], .82)
        self.assertEqual(indices, (0, 1))

    def test_unreliable_registration_does_not_merge(self):
        other = np.roll(self.raw, 37, axis=0)
        indices, _ = appearance.representatives((self.raw, other), self.grids)
        self.assertEqual(indices, (0, 1))

    def test_similar_pair_requires_positive_registration(self):
        pair = (self.raw, 255-self.raw)
        info = dict(grids=self.grids, similar=True)
        with patch.object(layers, 'separate', return_value=(pair, info)):
            pics, result = layers.hypotheses(self.raw)
        self.assertFalse(pics)
        self.assertEqual(result['reason'], 'indistinct')

    def test_single_representative_is_unwarped_and_reported_by_cli(self):
        other = np.roll(self.raw, 3, axis=1)
        info = dict(grids=self.grids)
        with tempfile.TemporaryDirectory() as folder, \
             patch.object(layers, 'separate', return_value=((self.raw, other), info)):
            src = Path(folder)/'raw.png'
            src.write_bytes(cv2.imencode('.png', self.raw)[1].tobytes())
            target = Path(folder)/'study'
            layers.run(src, target)
            report = json.loads((target/'result.json').read_text('utf8'))
            self.assertEqual(report['retained_layers'], [2])
            self.assertEqual(len(report['candidates']), 1)
            restored = cv2.imdecode(np.frombuffer((target/'layer-1.png').read_bytes(), 'u1'), 1)
            np.testing.assert_array_equal(restored, other)
            self.assertFalse((target/'layer-2.png').exists())
