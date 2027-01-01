import unittest

import numpy as np

try:
    import torch
except ImportError:
    torch = None


@unittest.skipIf(torch is None, "Requires the training environment")
class CoherentTests(unittest.TestCase):
    def test_ownership(self):
        from portrait_fit_coherent_974 import crops
        data = np.zeros((3, 5, 512, 512), np.uint8)
        data[:] = np.arange(3)[:, None, None, None]
        x = crops(data, np.random.default_rng(2), 12)
        self.assertEqual(x.shape, (48, 5, 48, 48))
        grouped = x.reshape(12, -1)
        self.assertTrue((grouped == grouped[:, :1]).all())

    def test_inconsistent_regions_penalized(self):
        from portrait_fit_coherent_974 import shared_loss
        a = torch.zeros(4, 5, 4)
        a[:, 1:] = torch.eye(4)
        consistent = shared_loss(a, a[:, 1:])
        torch.testing.assert_close(consistent, shared_loss(a.flip(2), a[:, 1:].flip(2)))
        a[:2] = a[:2].flip(2)
        self.assertGreater(shared_loss(a, a[:, 1:]).item(), consistent.item())

    def test_missing_region(self):
        from portrait_fit_coherent_974 import shared_loss
        with self.assertRaises(ValueError):
            shared_loss(torch.zeros(3, 5, 4), torch.zeros(3, 4, 4))

    def test_flat(self):
        from portrait_fit_coherent_974 import loss
        output = torch.ones(4, 5, 48, 48, requires_grad=True)
        z = loss(output, torch.ones(4, 4, 48, 48))
        z.backward()
        self.assertTrue(torch.isfinite(output.grad).all())