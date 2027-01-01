import unittest

import numpy as np
import torch

from portrait_fit_sector_986 import objective, sector_weights


class TestSectorTraining(unittest.TestCase):
    def test_indexing_and_rotations(self):
        path = np.array([[[5, 0], [0, 5], [-5, 0], [0, -5]]], float)
        w = sector_weights(path)
        np.testing.assert_array_equal(w.argmax(1), [[0, 1, 2, 3]])
        np.testing.assert_allclose(w.sum(1), 1., atol=1e-6)
        np.testing.assert_allclose(w, sector_weights(path+[8., -2.]))
        rotated = path[..., ::-1]*[1., -1.]
        np.testing.assert_allclose(np.roll(w, -1, axis=1), sector_weights(rotated))

    def test_static_and_invalid(self):
        np.testing.assert_allclose(sector_weights(np.ones((2, 4, 2))), .25)
        for path in (np.zeros((1, 2, 4)), np.full((2, 4, 2), np.nan)):
            with self.assertRaises(ValueError):
                sector_weights(path)

    def test_correct_alignment_beats_permutation(self):
        torch.manual_seed(986)
        a = torch.randn(2, 5, 48, 48, requires_grad=True)
        b = a[:, 1:].detach()
        w = torch.eye(4).expand(2, -1, -1)
        loss = objective(a, b, w)
        self.assertLess(loss.item(), objective(a, b.flip(1), w).item())
        self.assertTrue(torch.allclose(loss, objective(a, b.flip(1), w.flip(2))))
        loss.backward()
        self.assertTrue(torch.isfinite(a.grad).all())