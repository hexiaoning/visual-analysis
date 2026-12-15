import unittest

import numpy as np

from portrait_midpoint_refinement import midpoint_terms, proposals


class SpatialLens:
    def __init__(self, scale):
        self.scale = scale

    def forward(self, image):
        return np.roll(self.scale*image, 1, axis=1)

    def adjoint(self, image):
        return self.scale*np.roll(image, -1, axis=1)


class MidpointTests(unittest.TestCase):
    def setUp(self):
        self.raw = np.full((6, 8, 3), 128, np.uint8)
        self.mask = np.ones((6, 8, 1), np.float32)
        self.pair = np.stack([self.raw-6, self.raw+4])
        self.lens = SpatialLens(np.linspace(.3, 1., 8, dtype=np.float32)[None, :, None])

    def test_matches_exact_local_inverse_with_nontrivial_adjoint(self):
        center, gap, delta, weak = midpoint_terms(self.raw, self.pair, self.lens, ridge=.1)
        scale = self.lens.scale
        np.testing.assert_allclose(delta, (127.5-center*scale)*scale/(scale**2+.1), atol=2.e-4)
        np.testing.assert_allclose(weak, gap*.01/(scale**2+.01), atol=1.e-5)
        self.assertTrue(np.all(weak[:, 0] > weak[:, -1]))

    def test_quantization_cell_needs_no_correction(self):
        lens = SpatialLens(1.)
        pair = np.stack([self.raw-1, self.raw])
        _, _, delta, _ = midpoint_terms(self.raw, pair, lens)
        np.testing.assert_array_equal(delta, 0.)
        _, _, delta, _ = midpoint_terms(self.raw, pair, lens, deadband=0.)
        self.assertGreater(delta.min(), .49)

    def test_endpoint_swap_preserves_both_alternatives(self):
        a = dict(proposals(self.raw, self.pair, self.lens, self.mask))
        b = dict(proposals(self.raw, self.pair[::-1], self.lens, self.mask))
        self.assertEqual(len(a), 63)
        for name, frame in a.items():
            fields = name.split('/')
            if fields[-1] != 'center':
                fields[-2] = str(-float(fields[-2]))
            np.testing.assert_array_equal(frame, b['/'.join(fields)])

    def test_invalid_inputs(self):
        for kw in [dict(ridge=0.), dict(steps=0), dict(deadband=.51), dict(ridge=np.nan)]:
            with self.assertRaises(ValueError):
                midpoint_terms(self.raw, self.pair, self.lens, **kw)
        with self.assertRaises(ValueError):
            midpoint_terms(self.raw, self.pair[0], self.lens)
        with self.assertRaises(ValueError):
            next(proposals(self.raw, self.pair, self.lens, self.mask+1.))
