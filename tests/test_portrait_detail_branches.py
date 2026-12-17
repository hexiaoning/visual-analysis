import unittest
from unittest.mock import patch

import cv2
import numpy as np

import portrait_detail_branches as method


def zoom(x, level):
    y = np.repeat(np.repeat(x, 2, axis=2), 2, axis=3)
    return np.repeat(y, 4, axis=1)


class DetailBranchTests(unittest.TestCase):
    def test_replay_and_scale(self):
        rng = np.random.default_rng(12)
        for n in (32, 64, 128, 256):
            x = rng.integers(0, 256, (n, n, 3), dtype=np.uint8)
            x[0] = (0, 255, 32)
            y = x.copy()
            levels = []

            def run(data, level):
                levels.append(level[0, 0, 0, 0])
                return zoom(data, level)
            q = method.restore(x, run, 2)
            np.testing.assert_allclose(levels, np.arange(np.log2(n/64.), 3)*.15)
            np.testing.assert_array_equal(method.BlockMeanCamera(512//n).forward(q), y)
            np.testing.assert_array_equal(x, y)

    def test_two_branches_do_not_force_a_duplicate(self):
        x = np.full((32, 32, 3), 108, np.uint8)
        x[:, :10] = 38
        rows = method.predict(x, zoom, lambda pic: pic)
        self.assertEqual([i for i, _, _ in rows], [0])
        np.testing.assert_array_equal(method.BlockMeanCamera(16).forward(rows[0][1]), x)
        with patch.object(method, 'different', side_effect=[True, False]):
            self.assertEqual(method.select([x, x]), [0])
        with patch.object(method, 'different', return_value=True):
            self.assertEqual(method.select([x, x]), [0, 1])

    def test_invalid_models(self):
        x = np.zeros((64, 64, 3), np.uint8)
        for fn in (lambda x, t: np.zeros_like(x), lambda x, t: zoom(x, t)*np.nan):
            with self.assertRaises(ValueError):
                method.restore(x, fn)
        with self.assertRaises(ValueError):
            method.predict(x, zoom, lambda pic: pic.astype('f'))
        with self.assertRaises(ValueError):
            method.restore(x, zoom, -1)
        with self.assertRaises(ValueError):
            method.predict(x[:31], zoom, lambda pic: pic)
        with self.assertRaises(ValueError):
            method.select([])

    def test_reject_wrong_camera(self):
        x = np.zeros((64, 64, 3), np.uint8)
        a = cv2.resize(x, (512, 512))
        with self.assertRaises(ValueError):
            method.recover(x, a, a+3)

    def test_offline_missing_model(self):
        with self.assertRaises(FileNotFoundError):
            method.local_runner('missing-local-detail-weights.onnx')

    def test_screen_candidates_require_two_kinds_of_support(self):
        import portrait_glare_hypotheses as glare

        q = dict(correlation=.95, mean=.93, low=.82, detail=3.4)
        pool = [('a', 1, q, None), ('b', 2, dict(q, detail=2.), None),
                ('c', 3, dict(q, correlation=.72), None)]
        with patch.object(glare, 'distinct', return_value=None):
            self.assertEqual([i[0] for i in method.select_screen(pool, None)], ['a'])
        with patch.object(glare, 'distinct', return_value='mouth'):
            rows = method.select_screen(pool, None)
            self.assertEqual([i[0] for i in rows], ['a', 'b'])
            self.assertEqual(rows[1][2]['difference'], 'mouth')
        self.assertEqual(method.select_screen(pool[2:], None), [])
