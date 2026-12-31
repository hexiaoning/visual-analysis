import unittest
import numpy as np
from unittest.mock import patch
from portrait_exposure_decomposition import temporal_modes, candidates, choose


class DecompositionTest(unittest.TestCase):
    def test_reversal(self):
        rng = np.random.default_rng(1)
        noise = rng.standard_normal((2, 5, 512, 512), dtype='f')
        a, e = temporal_modes(noise)
        noise[1, 1:] = noise[1, 1:][::-1].copy()
        b, f = temporal_modes(noise)
        np.testing.assert_allclose(e, f, atol=1e-6)
        np.testing.assert_allclose(abs(a), abs(b), atol=.0005)
        np.testing.assert_allclose((a[:, 192:418, 128:384]**2).mean((1, 2)), e, atol=1e-6)

    def test_constant(self):
        p = np.full((1, 5, 512, 512), 120, 'f')
        bank, energy = candidates(np.zeros((512, 512, 3), 'uint8'), p)
        self.assertEqual(bank.shape, (13, 512, 512, 3))
        self.assertTrue((bank == 120).all())
        self.assertTrue((energy == 0).all())

    def test_pair_replay(self):
        p = np.random.default_rng(23).uniform(-20, 280, (1, 5, 512, 512)).astype('f')
        bank, _ = candidates(np.full((512, 512, 3), 127, 'uint8'), p)
        for a, b in zip(bank[1::2], bank[2::2]):
            np.testing.assert_array_equal(a.astype(int)+b, 2*bank[0].astype(int))

    @patch("portrait_exposure_decomposition.visible_pair")
    def test_pair_selection(self, check):
        quality = np.ones(13)
        check.return_value = False
        self.assertEqual(choose(range(13), quality, quality), [0])
        check.return_value = True
        quality[2] = .4
        self.assertEqual(choose(range(13), quality, np.ones(13)), [3, 4])

    def test_shape(self):
        with self.assertRaises(ValueError):
            temporal_modes(np.zeros((1, 4, 512, 512)))
        with self.assertRaises(ValueError):
            choose([None], [1], [1])
