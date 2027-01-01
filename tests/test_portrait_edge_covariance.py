import unittest
import numpy as np

from portrait_edge_covariance import analyze, decompose, proposals, responses, statistics


class EdgeCovarianceTest(unittest.TestCase):
    def setUp(self):
        self.a = np.random.default_rng(28).uniform(20, 220, (32, 64, 64)).astype('f')

    def test_identity_preserves_input(self):
        bank = statistics(np.repeat(self.a[:, None], 5, axis=1))
        raw = self.a[0].copy()
        out = proposals(decompose(raw, bank))
        self.assertEqual(out.shape, (14, 64, 64))
        np.testing.assert_allclose(out, 0, atol=.0001)
        np.testing.assert_array_equal(self.a[0], raw)

    def test_signed_response(self):
        refs = np.roll(self.a, 1, 2)
        bank = statistics(np.stack([self.a, refs, refs, refs, refs], axis=1))
        _, filt, _ = responses(self.a[:1], bank)
        self.assertLess(float(filt[0, 0, 12].imag), -.4)
        self.assertEqual(filt[0, 0, 0], 0)
        parts = decompose(self.a[0], bank)
        views = proposals(parts)
        self.assertLess(float(np.abs(views).max()), 40.01)
        self.assertGreater(np.linalg.norm(views[1]-views[2]), 10.)

    def test_flat_and_invalid(self):
        bank = statistics(np.repeat(self.a[:, None], 5, axis=1))
        np.testing.assert_allclose(decompose(np.full((96, 128), 155), bank), 0, atol=.001)
        with self.assertRaises(ValueError):
            analyze(self.a[:, :32])
        with self.assertRaises(ValueError):
            statistics(self.a)
        with self.assertRaises(ValueError):
            responses(self.a, bank, 33)
        with self.assertRaises(ValueError):
            decompose(self.a[0, 1:], bank)
        with self.assertRaises(ValueError):
            proposals(self.a[:2])
