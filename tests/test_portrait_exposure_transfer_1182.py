import unittest
import numpy as np
try:
    import torch
except ModuleNotFoundError:
    torch = None


@unittest.skipIf(torch is None,'research training environment required')
class ExposureTransfer(unittest.TestCase):
    def setUp(self):
        import portrait_exposure_transfer_1182 as api
        self.api = api
        torch.set_num_threads(1)
        torch.manual_seed(1182)

    def test_zero_residual(self):
        model = self.api.network()
        for p in model.parameters():
            p.detach().zero_()
        x = np.random.default_rng(31).integers(0,256,(50,52,3),dtype='u1')
        np.testing.assert_array_equal(self.api.predict(model,x),np.stack([x]*5))

    def test_order_invariance(self):
        x = torch.randn(2,5,32,32,requires_grad=True)
        y = torch.randn(2,8,32,32)
        loss = self.api.objective(x,y)
        torch.testing.assert_close(loss,self.api.objective(x[:,[0,1,4,2,3]],y[:,[0,7,6,5,4,3,2,1]]))
        loss.backward()
        self.assertTrue(torch.isfinite(x.grad).all())

    def test_distinct_coverage(self):
        y = torch.zeros(1,8,32,32)
        y[:,1:4] = -1
        y[:,5:] = 1
        x = torch.zeros(1,5,32,32)
        before = self.api.objective(x,y)
        x[:,2] = -1
        x[:,3] = 1
        self.assertGreater(before.item(),0)
        self.assertEqual(self.api.objective(x,y).item(),0)

    def test_bad_shape(self):
        with self.assertRaises(ValueError):
            self.api.features(np.zeros((64,64),'u1'))
        with self.assertRaises(ValueError):
            self.api.objective(torch.zeros(2,4,32,32),torch.zeros(2,8,32,32))

    def test_uniform_offsets_cannot_replace_contours(self):
        p = torch.zeros(1,5,48,48)
        t = torch.zeros(1,8,48,48)
        t[:,1,:,24:] = 2
        t[:,2,:,:24] = 2
        a = self.api.contour_spread(p,t)
        p[:,2:] += torch.arange(3)[None,:,None,None]
        torch.testing.assert_close(a,self.api.contour_spread(p,t))
        self.assertGreater(a.item(),0)
        torch.testing.assert_close(self.api.contour_spread(p,torch.zeros_like(t)),torch.tensor(0.))