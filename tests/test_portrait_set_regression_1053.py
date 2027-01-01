import unittest
import torch
from portrait_set_regression_1053 import SetDecoder, assign, objective


class SetTests(unittest.TestCase):
    def test_bijection(self):
        x=torch.randn(3,4,32,32)
        y=x[:,[1,3,0,2]]
        torch.testing.assert_close(assign(x,y),x)
        torch.testing.assert_close(objective(x,y),objective(x,x))

    def test_shape_gradient(self):
        model=SetDecoder()
        z=model(torch.randn(2,1,8,8))
        self.assertEqual(z.shape,(2,4,64,64))
        objective(z,torch.randn_like(z)).backward()
        self.assertTrue(all(torch.isfinite(p.grad).all() for p in model.parameters()))

    def test_bad(self):
        with self.assertRaises(ValueError):
            assign(torch.zeros(2,3,32,32),torch.zeros(2,3,32,32))

    def test_local_training(self):
        from portrait_set_regression_1053 import local_objective
        a=torch.randn(2,4,64,64,requires_grad=True)
        b=torch.randn_like(a)
        x=local_objective(a,b)
        torch.testing.assert_close(x,local_objective(a,b[:,[2,1,0,3]]))
        x.backward()
        self.assertTrue(torch.isfinite(a.grad).all())