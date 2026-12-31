import unittest

import numpy as np
import openvino as ov
from openvino import opset13 as op

from portrait_style_rim import adjustable, direction, encoder, replay


class StyleRimTest(unittest.TestCase):
    def test_pair_cancellation(self):
        x = np.random.default_rng(857).normal(size=(3, 16, 512)).astype('f')
        delta = direction(np.stack([x, x+.5], 1))
        np.testing.assert_allclose(delta, .5, atol=1.e-6)
        with self.assertRaises(ValueError):
            direction([x])

    def test_style_graph(self):
        x = op.parameter([1, 16, 512], np.float32)
        codes = op.relu(x, name='/network/Reshape_1')
        model = ov.Model([op.multiply(codes, np.float32(i)) for i in range(16)], [x])
        source = np.ones((1, 16, 512), 'f')
        core = ov.Core()
        enc = core.compile_model(encoder(model), 'CPU')
        np.testing.assert_array_equal(enc([source])[0], source)
        net = core.compile_model(adjustable(model), 'CPU')
        for gain in (0., 2.):
            outputs = net([source, source*gain])
            for i in range(16):
                np.testing.assert_allclose(outputs[i], source*(1+gain)*i)

    def test_replay(self):
        p = np.random.default_rng(857).integers(0, 256, (512, 512, 3), dtype='uint8')
        scores = replay(p, p, [16., 4.])
        self.assertEqual(np.argmax(scores), 0)
        self.assertAlmostEqual(scores[0], 1., places=5)
        np.testing.assert_allclose(scores, replay(p, p, [-16., -4.]), atol=1.e-5)
        with self.assertRaises(ValueError):
            replay(p, p, [np.nan, 0.])
