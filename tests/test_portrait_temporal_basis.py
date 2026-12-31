import unittest
import torch

from portrait_temporal_basis import TemporalBasis, trajectory_loss


class TemporalBasisTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(900)
        self.truth = torch.rand(2, 4, 32, 40)*255
        self.perfect = torch.cat([self.truth.mean(1, keepdim=True), self.truth], 1)

    def test_one_sign_per_image(self):
        ref = self.truth.clone()
        ref[0] = ref[0].flip(0)
        torch.testing.assert_close(trajectory_loss(self.perfect, ref),
                                   trajectory_loss(self.perfect, self.truth))

    def test_reject_local_reversal_and_permutation(self):
        ref = self.truth.clone()
        ref[..., :20] = ref.flip(1)[..., :20]
        for alternate in (ref, self.truth[:, [0, 2, 1, 3]]):
            self.assertGreater(trajectory_loss(self.perfect, alternate).item(), .1)

    def test_gradient_all_modes(self):
        model = TemporalBasis()
        output = model(self.truth.mean(1, keepdim=True))
        self.assertEqual(output.shape, self.perfect.shape)
        trajectory_loss(output, self.truth).backward()
        gradients = model.end.weight.grad.reshape(5, -1)
        self.assertTrue(torch.isfinite(gradients).all())
        self.assertTrue((gradients.abs().sum(1) > 0).all())

    def test_linear_ramp(self):
        model = TemporalBasis()
        with torch.no_grad():
            model.end.weight.zero_()
            model.end.bias.zero_()
            model.end.bias[8:12] = 1.
            y = model(torch.zeros(1, 1, 32, 32))
        torch.testing.assert_close(y[0, :, 8, 8], torch.tensor([0., -24., -8., 8., 24.]))

    def test_invalid_shapes(self):
        with self.assertRaises(ValueError):
            trajectory_loss(self.perfect[..., :20], self.truth[..., :20])
