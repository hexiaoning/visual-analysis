import unittest

import cv2
import numpy as np

from portrait_dense_shutter import displacement, recover, render, shutter, tracked_displacement


class DenseShutterTests(unittest.TestCase):
    def test_replicated_boundary_and_interpolation(self):
        y, x = np.indices((7, 11), dtype='f')
        p = np.broadcast_to(np.array([.5, -.25], 'f'), (4, 7, 11, 2))
        a = shutter(p)
        expected = np.minimum(x+.5, 10)+2*np.maximum(y-.25, 0)
        np.testing.assert_allclose(a@(x+2*y).ravel(), expected.ravel(), atol=1.e-5)

    def test_reference_and_adjoint(self):
        rng = np.random.default_rng(852)
        p = rng.integers(-96, 97, (4, 14, 17, 2)).astype('f')/32
        y, x = np.indices((14, 17), dtype='f')
        a = shutter(p)
        u, v = rng.normal(size=(2, 14, 17))
        frames = [cv2.remap(u, x+d[..., 0], y+d[..., 1], cv2.INTER_LINEAR,
                            borderMode=cv2.BORDER_REPLICATE) for d in p]
        expected = np.average(frames, axis=0, weights=[1, 2, 2, 1])
        np.testing.assert_allclose(a@u.ravel(), expected.ravel(), atol=1.e-6)
        self.assertAlmostEqual((a@u.ravel())@v.ravel(), u.ravel()@(a.T@v.ravel()), places=8)

    def test_known_variable_motion(self):
        y, x = np.indices((49, 65), dtype='f')
        p = np.stack([np.stack([v*y/12., v*x/50.], -1) for v in (-1., -.3, .3, 1.)])
        original = 100+30*np.sin(x*.4)+25*np.cos(y*.3)
        raw = (shutter(p)@original.ravel()).reshape(x.shape)
        result = recover(raw, p)
        self.assertLess(np.linalg.norm(result-original), .4*np.linalg.norm(raw-original))

    def test_static(self):
        raw = np.full((512, 512, 3), 73, np.uint8)
        p = displacement(raw, [raw]*4)
        for candidate in render(raw, p):
            np.testing.assert_array_equal(candidate, raw)

    def test_invalid(self):
        with self.assertRaises(ValueError):
            shutter(np.full((4, 6, 6, 2), np.nan))
        with self.assertRaises(ValueError):
            recover(np.zeros((6, 6)), np.zeros((4, 6, 6, 2)), penalty=0)

    def test_reversal_and_known_translation(self):
        rng = np.random.default_rng(852)
        image = cv2.GaussianBlur(rng.integers(0, 256, (512, 512, 3), dtype=np.uint8),
                                 (0, 0), 1.5)
        states = [np.roll(image, dx, axis=1) for dx in (-3, -1, 1, 3)]
        flow = tracked_displacement(states)
        np.testing.assert_allclose(flow, tracked_displacement(states[::-1])[::-1],
                                   atol=1.e-4)
        span = (flow[0]-flow[-1])[64:-64, 64:-64]
        np.testing.assert_allclose(np.median(span, axis=(0, 1)), (6., 0.), atol=.5)
