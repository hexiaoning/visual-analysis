import unittest
import numpy as np
from portrait_sft_residual_1175 import learn,adjust,select,camera_for,confine,window


class Conditioning(unittest.TestCase):
    def test_variance_and_locality(self):
        rng = np.random.default_rng(175)
        residuals = [rng.normal(size=(4,256,n,n)).astype('f') for n in (16,16,32,32)]
        model = learn(residuals)
        inputs = [None]*15
        for i,n in enumerate([32,32,64,64],5):
            inputs[i] = np.zeros((1,256,n,n),'f')
        center = adjust(inputs,model,0)
        for mode in [1,2]:
            plus = adjust(inputs,model,mode)
            minus = adjust(inputs,model,-mode)
            for i in range(5,9):
                np.testing.assert_allclose(plus[i]+minus[i],2*center[i],atol=1e-6)
                self.assertEqual(0,np.count_nonzero(plus[i][:,:,:8,:]))
                self.assertEqual(0,np.count_nonzero(inputs[i]))
                self.assertGreater(np.linalg.norm(plus[i]-minus[i]),1.)
        residuals[2][0,0,0,0] = np.nan
        with self.assertRaises(ValueError):
            learn(residuals)
        with self.assertRaises(ValueError):
            window(16)

    def test_replay_and_duplicates(self):
        pic = np.random.default_rng(42).integers(256,size=(512,512,3),dtype='u1')
        for n in (32,64):
            cam = camera_for(np.zeros((n,n,3),'u1'))
            obs = cam.forward(pic)
            other = cam.project_smooth(obs,255-pic)
            pool = confine(obs,[pic,other,pic,other,pic,other])
            for x in pool:
                self.assertTrue(cam.contains(obs,x))
                np.testing.assert_array_equal(x[:208],pic[:208])
            ids = select(obs,pool,[1]*6,np.ones((6,1)))
            self.assertEqual(ids,[0,1])
            self.assertEqual(select(obs,pool,[0]*6,np.ones((6,1))),[])
            with self.assertRaises(ValueError):
                select(obs,pool,[1]*6,np.zeros((6,1)))