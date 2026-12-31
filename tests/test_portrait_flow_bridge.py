import unittest
from unittest.mock import patch

import numpy as np

from portrait_flow_bridge import SHAPE, constrain, runner


class FlowBridgeTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(11)
        self.x, self.y = rng.normal(size=(2, *SHAPE)).astype('f')

    def test_coarse_projection(self):
        for grid in (8, 16):
            a = constrain(self.x, self.y, grid)
            def coarse(p):
                return p.reshape(16, grid, 64//grid, grid, 64//grid).mean((2, 4))
            np.testing.assert_allclose(coarse(a), coarse(self.y), atol=1e-6)
            np.testing.assert_allclose(constrain(a, self.y, grid), a, atol=1e-6)
            self.assertGreater(np.std(a-self.y), .5)
            np.testing.assert_allclose(np.diff(a[:, :, ::2, :2], axis=3),
                                       np.diff(self.x[:, :, ::2, :2], axis=3), atol=1e-6)

    def test_invalid(self):
        with self.assertRaises(ValueError):
            constrain(self.x, self.y, 3)
        with self.assertRaises(ValueError):
            constrain(self.x, self.y*np.nan, 8)
        with self.assertRaises(ValueError):
            constrain(self.x[0], self.y, 8)

    def test_free_control_keeps_initial_draw(self):
        class Core:
            def read_model(self, path):
                return None

            def compile_model(self, model, device, options):
                return lambda xs: [model(*xs)]

        def encode(pic):
            return np.full(SHAPE, pic.mean(), dtype='f')

        def decode(z):
            return np.repeat(np.repeat(z[:, :3]*.12, 8, axis=2), 8, axis=3)

        def step(x, cond):
            return .95*x+.1*cond

        stages = self.x, encode, [step]*5, decode
        with patch('openvino.Core', Core), patch('portrait_flow_bridge.stages', return_value=stages):
            sample = runner('fixture')
            p = np.zeros((512, 512, 3), dtype=np.uint8)
            a = sample(p, unprojected=True)
            b = sample(p, guide=255-p, unprojected=True)
            np.testing.assert_array_equal(a[3:], b[3:])
            np.testing.assert_array_equal(a[:3], sample(p))
            self.assertFalse(np.array_equal(a[1], a[2]))
            self.assertFalse(np.array_equal(a[0], b[0]))
            c = sample(p, grid=(64,)*5)
            np.testing.assert_array_equal(c[0], c[1])
            np.testing.assert_array_equal(c[0], c[2])

    def test_shared_details(self):
        from portrait_flow_bridge import shared_detail
        a = np.full((512, 512, 3), 120, dtype=np.uint8)
        b = a.copy()
        b[::2] = 165
        mean, left, right = shared_detail(a, b, a)
        np.testing.assert_array_equal(mean, a)
        rev = shared_detail(a, a, b)
        np.testing.assert_array_equal(left, rev[2])
        np.testing.assert_array_equal(right, rev[1])
        both = shared_detail(a, b, b)
        self.assertGreater(both[0].std(), 5.)
        np.testing.assert_array_equal(both[1], both[2])
