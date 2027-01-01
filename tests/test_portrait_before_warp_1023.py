import unittest
from unittest.mock import patch

import numpy as np
import portrait_before_warp_1023 as m


def zero(inputs):
    return [np.zeros((1, 3, 448, 448), 'f')]


class BeforeWarp(unittest.TestCase):
    def test_constant_field(self):
        x = np.full((448, 448, 3), 110, 'uint8')
        self.assertEqual(m.channels(x).shape, (2, 448, 448))
        for y in m.restore(x, zero):
            np.testing.assert_array_equal(y, x)
        with self.assertRaises(ValueError):
            m.channels(x[:400])

    def test_bad_model(self):
        frame = np.zeros((448, 448, 3), 'uint8')
        with self.assertRaises(ValueError):
            m.restore(frame, lambda inputs: [np.full((1, 3, 448, 448), np.nan, 'f')])

    def test_retry_preserves_observation(self):
        x = np.random.default_rng(1023).integers(0, 256, (780, 740, 3), dtype='uint8')
        matrix = np.float64([[1, 0, -300], [0, 1, -300]])
        def align(view):
            if view.shape[0] == 1140:
                return matrix, .7
        raw, geo = m.locate_native(x, align)
        np.testing.assert_array_equal(raw, x[152:600, 152:600])
        np.testing.assert_allclose(geo, [[1, 0, 32], [0, 1, 32]])
        self.assertEqual(matrix[0, 2], -300)

    def test_no_detection(self):
        x = np.zeros((448, 448, 3), 'uint8')
        bank, r = m.portrait(x, lambda img: None, None, None, None)
        self.assertFalse(bank)
        self.assertFalse(r['ids'])
        with self.assertRaises(ValueError):
            m.locate_native(x[:400], None)

    def test_reject_duplicates(self):
        frame = np.full((448, 448, 3), 120, 'uint8')
        align = lambda im: (np.float32([[1, 0, 32], [0, 1, 32]]), .9)
        with patch.object(m, 'fit', return_value=dict(eye=.95, train=.85)), \
                patch.object(m, 'distinct_views', return_value=lambda a, b: False):
            pics, r = m.portrait(frame, align, zero, lambda x: .9, lambda x: x)
            self.assertEqual(len(pics), 4)
            self.assertEqual(r['ids'], [0])
            _, r = m.portrait(frame, align, zero, lambda x: 0., lambda x: x)
            self.assertEqual(r['ids'], [])

    def test_gain_preserves_agreement_and_boundary(self):
        rng = np.random.default_rng(1023)
        base = rng.integers(0, 256, (512, 512, 3), dtype='uint8')
        np.testing.assert_array_equal(m.supported_detail(base, base), base)
        guide = np.full_like(base, 100)
        out = m.supported_detail(base, guide)
        np.testing.assert_array_equal(out[:80], guide[:80])
        self.assertGreater(out[200:320, 200:320].std(), 15)
        with self.assertRaises(ValueError):
            m.supported_detail(guide, base[:320])

    def test_guard(self):
        n = dict(ids=[1], eligible=[False, True], input_edge=1., edge=[1., 1.25], eye=[0., .993])
        self.assertTrue(m.prefer_sensor(n, dict(ids=[0])))
        for ids in ([], [0, 1]):
            self.assertFalse(m.prefer_sensor(n, dict(ids=ids)))
        for changes in (dict(input_edge=0.), dict(eye=[0., .98]), dict(edge=[1., 1.5]),
                        dict(ids=[]), dict(eligible=[False, False])):
            self.assertFalse(m.prefer_sensor(dict(n, **changes), dict(ids=[0])))

    def test_pair_unchanged(self):
        x = np.zeros((448, 448, 3), 'uint8')
        matrix = np.float32([[1, 0, 32], [0, 1, 32]])
        bank, r = m.route(x, matrix, None, None, lambda im: ([im, im], dict(ids=[0, 1])))
        self.assertEqual(r['ids'], [0, 1])
        self.assertEqual(len(bank), 2)
        self.assertEqual(r['source'], 'aligned')