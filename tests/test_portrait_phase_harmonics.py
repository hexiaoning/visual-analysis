import unittest
import numpy as np
from portrait_phase_harmonics import spectrum, predictors, moments, train, reconstruct
from portrait_detail_gate import joint_hits, detail_gate


class EvidenceTest(unittest.TestCase):
    def test_phase_covariance(self):
        data = np.random.default_rng(8).normal(size=(3, 32, 32))
        freq = np.fft.fft2(data).astype('complex64')
        shifted = np.fft.fft2(np.roll(data, (3, -2), axis=(1, 2))).astype('complex64')
        ramp = np.exp(-2j*np.pi*(3*np.fft.fftfreq(32)[:, None]-2*np.fft.fftfreq(32)))
        np.testing.assert_allclose(predictors(freq)*ramp[None, :, :, None],
                                   predictors(shifted), atol=4e-5)

    def test_dc(self):
        self.assertFalse(spectrum(np.ones((1, 32, 32), 'f')).any())

    def test_constant(self):
        y = np.full((5, 5, 32, 32), 130, 'f')
        stats = moments(y)
        out = reconstruct(np.full((73, 98, 3), 130, np.uint8), stats)
        self.assertEqual(out.shape, (6, 73, 98, 3))
        self.assertTrue((out == 130).all())

    def test_reference_strength(self):
        c = np.ones((3, 2, 4))
        e = c.copy()
        e[0, 0] = [.5, 1., 2., 1.]
        c[1, 0, 3] = 0
        h = np.ones((2, 4), bool)
        h[1, 1] = False
        np.testing.assert_array_equal(joint_hits(h, c, e),
                                      [[0, 1, 0, 0], [1, 0, 1, 1]])

    def test_validation(self):
        with self.assertRaises(ValueError):
            detail_gate(np.ones((3, 4)), np.ones((3, 5)))
        with self.assertRaises(ValueError):
            train(np.zeros((3, 3)))
        with self.assertRaises(ValueError):
            moments(np.zeros((5, 32, 32)))
