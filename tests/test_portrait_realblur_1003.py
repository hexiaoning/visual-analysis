import unittest

import numpy as np
from portrait_realblur_1003 import render, tile_input, transfer
from portrait_stage_span_1003 import ceiling, compare_spans


class TileTest(unittest.TestCase):
    def test_identity(self):
        raw = np.random.default_rng(5).integers(0, 256, (512, 512, 3), dtype='uint8')
        tile, transform = tile_input(raw, np.eye(2, 3))
        np.testing.assert_allclose(transform@np.array([127.5, 127.5, 1]), [255.5, 287.5])
        stages = np.stack([tile]*3)
        out = render(raw, tile, stages, transform)
        np.testing.assert_array_equal(out, np.stack([raw]*3))

    def test_transfer(self):
        stages = np.full((3, 512, 512, 3), 64, 'uint8')
        fused = np.full((512, 512, 3), 128, 'uint8')
        np.testing.assert_array_equal(transfer(stages, fused), 64)
        fused[256, 256] = 255
        self.assertTrue((transfer(stages, fused)[:, 256, 256] > 64).all())

    def test_native(self):
        raw = np.zeros((448, 448, 3), 'uint8')
        raw[120, 120] = 255
        tile, transform = tile_input(raw, np.float64([[2, 0, 16], [0, 2, 48]]))
        np.testing.assert_array_equal(tile[128, 128], [255]*3)
        np.testing.assert_allclose(transform@[128, 128, 1], [256, 288])

    def test_invalid(self):
        with self.assertRaises(ValueError):
            tile_input(np.zeros((5, 5, 3), 'uint8'), np.zeros((2, 3)))


class SpanTest(unittest.TestCase):
    def test_duplicate(self):
        basis = np.eye(3)
        values = compare_spans(basis, [[.3, .4, 0]], [[0, 0], [0, 1], [2]])
        np.testing.assert_allclose(values[:, 0], [.3, .5, 0], atol=1e-10)

    def test_unavailable(self):
        with self.assertRaises(ValueError):
            ceiling(np.eye(2), 2)
        with self.assertRaises(ValueError):
            compare_spans(np.eye(2), np.eye(2), [[0, 2]])

    def test_projection(self):
        rng = np.random.default_rng(6)
        p = rng.normal(size=(6, 200))
        q = rng.normal(size=(4, 200))
        oracle = np.linalg.lstsq(p.T, q.T, rcond=None)[0]
        result = compare_spans(p, q, [list(range(6))])
        np.testing.assert_allclose(np.linalg.norm(p.T@oracle, axis=0), result[0])