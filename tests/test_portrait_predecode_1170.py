import unittest
import numpy as np
from portrait_predecode_1170 import fields, decode_view, camera_for


class Predecode(unittest.TestCase):
    def test_views(self):
        obs = np.random.default_rng(44).integers(40,210,size=(32,32,3),dtype='u1')
        seen = []
        def decode(x):
            seen.append(x.copy())
            return x
        for f in fields():
            direct,fitted = decode_view(obs,f,decode)
            for pic in (direct,fitted):
                self.assertTrue(camera_for(obs).contains(obs,pic))
        self.assertEqual(len(seen),2)
        self.assertFalse(np.array_equal(*seen))
        np.testing.assert_array_equal(seen[0][:128],seen[1][:128])

    def test_constant(self):
        obs = np.full((64,64,3),97,'u1')
        for pic in decode_view(obs,fields()[0],lambda x:x):
            self.assertTrue((pic==97).all())

    def test_validation(self):
        field = fields()[0]
        field[50,50] = np.nan
        with self.assertRaises(ValueError):
            decode_view(np.zeros((64,64,3),'u1'),field,None)

    def test_merge(self):
        from portrait_predecode_1170 import reconcile
        x = np.random.default_rng(5).integers(256,size=(512,512,3),dtype='u1')
        for n in (32,64):
            cam = camera_for(np.zeros((n,n,3),dtype='u1'))
            obs = cam.forward(x)
            np.testing.assert_array_equal(x,reconcile(obs,x,x))
            y = cam.project_smooth(obs,np.roll(x,2,axis=1))
            self.assertTrue(cam.contains(obs,reconcile(obs,x,y)))

    def test_bad_merge(self):
        from portrait_predecode_1170 import reconcile
        x = np.full((512,512,3),128,'u1')
        with self.assertRaises(ValueError):
            reconcile(np.zeros((64,64,3),'u1'),x,x)

    def test_pair(self):
        from portrait_predecode_1170 import choose
        rng = np.random.default_rng(24)
        center, delta = rng.normal(size=(2,512,512,3))
        middle,a,b = [np.uint8(np.clip(128+38*center+k*25*delta,0,255)) for k in (0,1,-1)]
        self.assertEqual(choose([middle,a,b],[1]*3,[1,.9,.9]),[1,2])
        self.assertEqual(choose([a,a,a],[1]*3,[1,.9,.9]),[0])
        self.assertEqual(choose([a,b,a],[0]*3,[1,.9,.9]),[])