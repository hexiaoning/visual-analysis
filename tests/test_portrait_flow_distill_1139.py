import unittest

import torch
from torch.nn import functional as F

from portrait_flow_distill_1139 import ModeFit, estimates, loss, reflect


class FlowDistillTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        torch.manual_seed(1139)
        self.model = ModeFit()
        self.guide = torch.rand(1, 1, 32, 32)
        self.low = F.avg_pool2d(self.guide, 2)

    def test_flipping_preserves_physical_direction(self):
        flow = torch.ones(1, 2, 32, 32)
        source = (self.low, self.guide, self.guide, flow)
        mirrored = reflect(*source)
        torch.testing.assert_close(mirrored[3][:, 0], -flow[:, 0])
        torch.testing.assert_close(mirrored[3][:, 1], flow[:, 1])
        for a, b in zip(source, reflect(*mirrored)):
            torch.testing.assert_close(a, b)

    def test_symmetric_center(self):
        for factor in (2, 4):
            low = F.avg_pool2d(self.guide, factor)
            a = estimates(self.model, low, self.guide)
            b = estimates(self.model, low.flip(-1), self.guide.flip(-1))
            self.assertEqual(a.shape, (6, 2, 32, 32))
            torch.testing.assert_close(a[0, 0], -b[0, 0].flip(-1))
            torch.testing.assert_close(a[0, 1], b[0, 1].flip(-1))
            self.assertFalse(a.requires_grad)

    def test_training(self):
        teacher = torch.rand(1, 2, 32, 32)
        cost = loss(self.model, self.low, self.guide, self.guide, teacher)
        cost.backward()
        for p in self.model.parameters():
            self.assertTrue(torch.isfinite(p.grad).all())

    def test_bad_grid(self):
        with self.assertRaises(ValueError):
            estimates(self.model, self.low, self.guide[..., :28])
        with self.assertRaises(ValueError):
            estimates(self.model, self.low, self.guide*torch.nan)

    def test_consensus_rejects_invalid_and_respects_bounds(self):
        from portrait_flow_distill_1139 import local_consensus
        guide = torch.rand(1, 1, 128, 128)
        low = F.avg_pool2d(guide, 2)
        modes = torch.zeros(6, 2, 128, 128)
        torch.testing.assert_close(local_consensus(low, guide, modes), modes[:1])
        modes[0] = 2.
        out = local_consensus(low, guide, modes)
        self.assertTrue((out >= 0.).all())
        self.assertTrue((out <= 2.).all())
        modes[1] = torch.nan
        with self.assertRaises(ValueError):
            local_consensus(low, guide, modes)