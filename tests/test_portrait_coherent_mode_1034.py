import unittest

import numpy as np

from portrait_coherent_mode_1034 import principal, propose


class CoherentModes(unittest.TestCase):
    def test_global_camera(self):
        shifts = np.arange(8).reshape(4, 1, 1, 2)
        f, c = principal(np.broadcast_to(shifts, (4, 64, 64, 2)))
        self.assertFalse(f.any() or c.any())

    def test_reconstruct(self):
        field = np.random.default_rng(5).normal(size=(64, 64, 2))
        field -= field[22:52, 16:48].mean((0, 1))
        bank = np.array([-1., -.5, .5, 1.])[:, None, None, None]*field
        for samples in (bank, bank[[2, 0, 3, 1]]):
            f, c = principal(samples)
            np.testing.assert_allclose(c[:, None, None, None]*f, samples, atol=2.e-6)

    def test_invalid(self):
        with self.assertRaises(ValueError):
            principal(np.full((4, 64, 64, 2), np.nan))

    def test_flat(self):
        pic = np.full((512, 512, 3), 128, 'uint8')
        for q in propose(pic, pic, [pic]*4):
            np.testing.assert_array_equal(q, pic)

    def test_texture_guard(self):
        from portrait_coherent_mode_1034 import transfer
        pic = np.full((512, 512, 3), 128, 'uint8')
        noisy = np.random.default_rng(1).integers(0, 256, pic.shape, 'uint8')
        np.testing.assert_array_equal(transfer(pic, noisy), pic)
        np.testing.assert_array_equal(transfer(pic, pic), pic)