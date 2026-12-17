import unittest
from unittest.mock import patch

import numpy as np

import portrait_octave_guides as method


class OctaveTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rng = np.random.default_rng(680)
        cls.p = cls.rng.integers(0, 256, (512, 512), dtype=np.uint8)
        cls.model = method.fit([cls.p])

    def test_repeated_fit_and_neutral_image(self):
        duplicate = method.fit([self.p])
        for k, v in self.model.items():
            np.testing.assert_array_equal(v, duplicate[k])
        raw = np.full((32, 32, 3), 132, np.uint8)
        y = method._guide(raw, self.model, 1.33)
        self.assertTrue(np.all(y == 132))

    def test_every_retained_face_replays_including_clipping(self):
        for size in (32, 64):
            raw = self.rng.integers(0, 256, (size, size, 3), dtype=np.uint8)
            raw[0] = [0, 255, 128]
            observed = raw.copy()
            rows = method.predict(raw, self.model, lambda image: image)
            self.assertTrue(rows)
            for i, pic, error in rows:
                self.assertGreaterEqual(error, 0)
                k = 512 // size
                sums = pic.astype(int).reshape(size, k, size, k, 3).sum((1, 3))
                np.testing.assert_array_equal((sums + k*k//2) // (k*k), observed)
            np.testing.assert_array_equal(raw, observed)

    def test_duplicate_support_and_clarity(self):
        face = np.repeat(self.p[:, :, None], 3, axis=2)
        pics = dict.fromkeys([0, 3, 4], face)
        self.assertEqual(method.choose(pics, {0: 4, 3: 4, 4: 4}), [0])
        self.assertEqual(method.choose(pics, {0: 4, 3: 3, 4: 2}), [3])
        with patch.object(method, 'different', return_value=True):
            self.assertEqual(method.choose(pics, {0: 3, 3: 4, 4: 6}), [0, 3])
            pics[3] = np.zeros_like(face)
            self.assertEqual(method.choose(pics, {0: 3, 3: 2, 4: 6}), [0])
        with patch.object(method, 'different', side_effect=[True, False]):
            self.assertEqual(method.choose(pics, {0: 3, 3: 2, 4: 3}), [0])

    def test_cpu_fallback_sticks(self):
        raw = np.zeros((32, 32, 3), np.uint8)
        cpu = (None, None, ['CPU'])
        with patch('portrait_style_feedback.split_runner', side_effect=[RuntimeError(), cpu]) as init:
            run = method.local_runner('local', self.model)
            with patch.object(method, 'predict', return_value=[]):
                self.assertEqual(run(raw), ([], ['CPU']))
                self.assertEqual(run(raw), ([], ['CPU']))
            self.assertEqual([c.args[1] for c in init.call_args_list], ['GPU', 'CPU'])

    def test_invalid_parameters(self):
        raw = np.zeros((32, 32, 3), np.uint8)
        with self.assertRaises(ValueError):
            method.fit([])
        for image in (raw[:16], raw.astype('f'), raw[:, :, 0]):
            with self.assertRaises(ValueError):
                method.predict(image, self.model, None)
        with self.assertRaises(ValueError):
            method.predict(raw, {}, None)
        with self.assertRaises(ValueError):
            method.predict(raw, self.model, lambda _: None)
