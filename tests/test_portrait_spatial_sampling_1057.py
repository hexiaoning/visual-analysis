import unittest
import numpy as np

from portrait_spatial_sampling_1057 import gates, controlled


class SpatialTest(unittest.TestCase):
    def test_schedule(self):
        rows = list(gates())
        self.assertEqual(len(set(map(tuple, rows))), 16)
        np.testing.assert_array_equal(rows[0], np.ones(5))
        for i in range(5):
            self.assertEqual(rows[i+1][i], 0)
            self.assertAlmostEqual(rows[i+6][i], 1.6)

    def test_affine(self):
        import openvino as ov
        ops = ov.opset13
        x = ops.parameter([1], np.float32)
        outputs = []
        for i in range(5):
            dims = [1, 1, 8 << i, 8 << i]
            for role in ("scale", "shift"):
                key = f"condition_{role}.{i}"
                y = ops.add(x, ops.constant(np.ones(dims, np.float32)))
                y.set_friendly_name(f"/network/{key}/{key}.2/Conv")
                outputs.append(ops.result(y))
        graph = ov.Model(outputs, [x])
        net = ov.Core().compile_model(controlled(graph), "CPU")
        g = np.array([0, .25, .5, 1, 1.5], np.float32)
        result = net([np.ones(1, np.float32), *g.reshape(5, 1)])
        for i, gate in enumerate(g):
            np.testing.assert_allclose(result[i*2], 1 + gate)
            np.testing.assert_allclose(result[i*2+1], 2 * gate)

    def test_unknown_graph(self):
        import openvino as ov
        x = ov.opset13.parameter([1], np.float32)
        with self.assertRaises(ValueError):
            controlled(ov.Model([x], [x]))