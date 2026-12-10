from unittest import TestCase

import numpy as np
from portrait_registered_blend import registered_blend


class PortraitRegisteredBlendTest(TestCase):
    def test_two_translations_place_the_sharp_edge_at_the_middle(self):
        a = np.zeros((8, 12, 3), dtype=np.float32)
        b = a.copy()
        a[:, 5:] = 255
        b[:, 7:] = 255
        forward = np.zeros((8, 12, 2), dtype=np.float32)
        forward[..., 0] = 2
        result, closure = registered_blend(a, b, forward, -forward, .5)
        np.testing.assert_array_equal(closure, 0)
        np.testing.assert_array_equal(result[:, 5], 0)
        np.testing.assert_array_equal(result[:, 6], 255)

    def test_endpoint_and_inconsistent_flow_controls(self):
        a = np.zeros((6, 8, 3), dtype=np.float32)
        a[:, 3:] = 40
        b = a + 5
        large = np.full((6, 8, 2), 4., dtype=np.float32)
        out, closure = registered_blend(a, b, large, large, 0.)
        np.testing.assert_array_equal(out, a)
        self.assertGreater(float(closure.min()), 10)
        aligned, _ = registered_blend(a, b, large, large, .5)
        np.testing.assert_allclose(aligned, .5*a+.5*b, atol=.001)
