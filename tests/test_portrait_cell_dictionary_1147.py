import unittest
import numpy as np
from portrait_cell_dictionary_1147 import (CellBook, CellFamily, Dictionary, balanced,
                                           conserve, phase_options, propose)
from portrait_feature_fidelity_1051 import camera_for


class DictionaryTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(1147)

    def test_exact_change_including_saturation(self):
        for side, fn in [(16, balanced), (24, conserve)]:
            x = self.rng.integers(0, 256, (side, side, 3), dtype=np.uint8)
            x[6:10] = 255
            x[12:15] = 0
            bank = fn(x, self.rng.normal(0, 50, (30, side, side)))
            delta = bank.astype(int)-x
            self.assertFalse(delta[:, [0, -1]].any())
            self.assertFalse(delta[:, :, [0, -1]].any())
            n = side if side == 16 else 12
            for j in range(0, side, n):
                for k in range(0, side, n):
                    self.assertFalse(delta[:, j:j+n, k:k+n].sum((1, 2)).any())

    def test_replay_through_sampling_and_recombination(self):
        crops = self.rng.integers(0, 256, (8, 288, 320), dtype=np.uint8)
        bank = self.rng.integers(0, 256, (5, 512, 512, 3), dtype=np.uint8)
        obs = np.full((32, 32, 3), 128, dtype=np.uint8)
        family = CellFamily(obs, bank[0], Dictionary(crops), 8)
        cam = camera_for(obs)
        self.assertTrue(cam.contains(obs, family.decode([4]*42)))
        small = CellBook(obs, bank[0], crops, 8)
        book = phase_options(small, bank, (0, 1))
        self.assertTrue(all(cam.contains(obs, q) for q in propose(book, obs)))
        x = book.base
        for j in range(4):
            phase = book.phase(j, x)
            x = phase.decode([9]*len(phase.parts))
        self.assertTrue(np.array_equal(book.decode([9]*180), x))
        self.assertTrue(cam.contains(obs, x))

    def test_bad_data(self):
        with self.assertRaises(ValueError):
            Dictionary(np.zeros((7, 288, 320), dtype=np.uint8))
        with self.assertRaises(ValueError):
            balanced(np.zeros((16, 16, 3), dtype=np.uint8), np.full((1, 16, 16), np.nan))