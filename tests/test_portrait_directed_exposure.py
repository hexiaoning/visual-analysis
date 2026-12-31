import unittest
import numpy as np
import torch

from portrait_directed_exposure import rightward, directed_loss
from portrait_shutter_axis import harmonics, train, components, steer


class DirectedTests(unittest.TestCase):
    def test_translation(self):
        x = torch.arange(40).float()[None, :] - torch.arange(4).float()[:, None]
        seq = x[:, None, :].expand(-1, 32, -1)
        batch = torch.stack([seq, seq.flip(0)])
        torch.testing.assert_close(rightward(batch), seq.expand_as(batch))
        out = torch.cat([batch.mean(1, keepdim=True), batch], 1)
        self.assertLess(directed_loss(out[:1], batch[:1]), directed_loss(out[1:], batch[1:]))

    def test_rotation(self):
        image = np.random.default_rng(1).normal(size=(192, 192))
        np.testing.assert_allclose(harmonics(np.rot90(image)), -harmonics(image), atol=1e-10)
        w = train([harmonics(image)], [[2, 3]])
        u = components(image, w)
        self.assertAlmostEqual(u@components(np.rot90(image), w), 0., places=7)
        mirrored = components(image[:, ::-1], w)
        self.assertAlmostEqual(abs(mirrored@(u*[1., -1.])), 1., places=7)

    def test_learn_known_double_angles(self):
        axes = np.array([[1., 0.], [0., 1.], [1., 1.], [1., -1.]])*4
        z = axes[:, 0]+1j*axes[:, 1]
        features = np.zeros((4, 16), dtype=complex)
        features[:, 3] = -(z/abs(z))**2
        w = train(features, axes)
        np.testing.assert_allclose(features@w, (z/abs(z))**2*4/4.5, atol=1e-9)

    def test_sign_reversal(self):
        x, y = np.random.default_rng(2).normal(size=(2, 5, 12, 12))
        a = steer(x, y, [.6, .8])
        b = steer(x, y, [-.6, -.8])
        np.testing.assert_allclose(a, b[[0, 4, 3, 2, 1]], atol=1e-6)
        np.testing.assert_allclose(steer(x, y, [0, 1]), y, atol=1e-6)

    def test_invalid(self):
        with self.assertRaises(ValueError):
            train(np.zeros((5, 16)), [[1, 0]])
        with self.assertRaises(ValueError):
            steer(np.zeros((5, 1, 1)), np.zeros((5, 1, 1)), [1, 1])
        with self.assertRaises(ValueError):
            rightward(torch.zeros(1, 3, 24, 24))
