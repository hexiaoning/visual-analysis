import unittest
import numpy as np
from portrait_family_bound_1055 import capacity,corner_mean,diverse_subset,face_variant,generate
from portrait_preimage import BlockMeanCamera


class FamilyTests(unittest.TestCase):
    def test_known_geometry(self):
        self.assertEqual(capacity(np.eye(10))['max_hits'],3)
        self.assertEqual(capacity(np.eye(10))['min_views'],4)
        self.assertEqual(capacity(np.ones((7,1)))['min_views'],1)
        self.assertIsNone(capacity(np.zeros((1,3)))['min_views'])

    def test_small_random(self):
        rng=np.random.default_rng(55)
        x=rng.normal(size=(20,16))
        x/=np.linalg.norm(x,axis=1,keepdims=True)
        result=diverse_subset(x)
        y=x[result['indices']]
        self.assertEqual(result['min_views'],capacity(y)['min_views'])
        for query in x:
            self.assertLessEqual((y@query>=.55).sum(),result['max_hits'])

    def test_corner_bound(self):
        from portrait_pose_control_1012 import describe,compare,WINDOWS
        rng=np.random.default_rng(55)
        img=rng.integers(0,256,(512,512,3),dtype='uint8')
        ref=np.roll(img,1,axis=0)
        mask=np.ones(img.shape[:2],'f')
        desc=describe(img,mask)
        parts=[]
        for x,y,w in WINDOWS:
            z=desc[0][y:y+88,x:x+w].astype('d').ravel()
            parts.append(.5*z/np.linalg.norm(z))
        self.assertGreaterEqual(np.concatenate(parts)@corner_mean(ref)+1.e-5,
                                compare(desc,describe(ref,mask))['g'])

    def test_exact(self):
        rng=np.random.default_rng(55)
        a,b=rng.integers(30,220,(2,512,512,3),dtype='uint8')
        cam=BlockMeanCamera(32)
        obs=cam.forward(a)
        self.assertTrue(cam.contains(obs,face_variant(a,b,32)))
        for x in generate(obs,lambda t:t):
            self.assertTrue(cam.contains(obs,x))

    def test_invalid(self):
        for x in (np.array([[np.nan]]),np.array([[1.2]]),np.empty((0,2))):
            with self.assertRaises(ValueError):
                capacity(x)