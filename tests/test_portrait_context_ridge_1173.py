import unittest
import numpy as np
from portrait_context_ridge_1173 import camera_for,example,fit,predict,render


class ContextRidge(unittest.TestCase):
    def test_two_scales(self):
        pic = np.random.default_rng(11).integers(256,size=(512,512,3),dtype='u1')
        for n in (32,64):
            cam = camera_for(np.zeros((n,n,3),'u1'))
            obs = cam.forward(pic)
            x,y = example(pic,obs,np.arange(500))
            model = fit(x,y,4)
            self.assertTrue(np.isfinite(predict(obs,model)).all())
            image = render(obs,pic,model,.65,1.6)
            self.assertFalse(np.array_equal(pic,image))
            self.assertTrue(cam.contains(obs,image))
            with self.assertRaises(ValueError):
                render(obs,pic,model,1.1)
            with self.assertRaises(ValueError):
                render(obs,pic,model,.65,np.nan)
            with self.assertRaises(ValueError):
                example(pic,255-obs,np.arange(20))

    def test_flat(self):
        obs = np.full((32,32,3),123,'u1')
        pic = np.full((512,512,3),123,'u1')
        model = fit(*example(pic,obs,np.arange(50)),groups=3)
        np.testing.assert_array_equal(render(obs,pic,model,1.),pic)
        with self.assertRaises(ValueError):
            predict(np.full((64,64,3),123,'u1'),model)

    def test_nonfinite(self):
        with self.assertRaises(ValueError):
            fit(np.full((128,25),np.nan),np.zeros((128,64)))