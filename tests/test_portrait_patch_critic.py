import unittest
import torch
from portrait_patch_critic import bands, critic_loss, PatchCritic, texture_loss


class PatchCriticTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(903)
        self.model = PatchCritic()
        self.x, self.y = torch.rand(2, 4, 1, 48, 48)*255
        self.obs = torch.rand_like(self.x)*255

    def test_detach(self):
        self.x.requires_grad_()
        critic_loss(self.model, self.obs, self.x, self.y).backward()
        self.assertIsNone(self.x.grad)
        self.assertGreater(self.model.net[0].weight.grad.abs().sum(), 0.)

    def test_frozen_critic(self):
        self.model.requires_grad_(False)
        self.x.requires_grad_()
        loss = texture_loss(self.model, self.obs, self.x, self.y)
        loss.backward()
        self.assertGreater(self.x.grad.abs().sum(), 0.)
        self.assertIsNone(self.model.net[0].weight.grad)
        torch.testing.assert_close(loss, texture_loss(
            self.model, self.obs, self.x, self.y[[1, 0, 3, 2]]))

    def test_flat(self):
        self.assertTrue((bands(torch.full_like(self.obs, 127)) == 0).all())

    def test_invalid(self):
        with self.assertRaises(ValueError):
            bands(self.x[..., :30])
        with self.assertRaises(ValueError):
            self.model(self.obs[:2], self.y)
