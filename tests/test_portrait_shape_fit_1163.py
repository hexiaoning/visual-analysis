import unittest
import cv2
import numpy as np
from portrait_shape_fit_1163 import fit, proposals, shortlist, camera_for


class ShapeFit(unittest.TestCase):
    def setUp(self):
        v,u = np.indices((320,384),dtype='f')
        self.a = np.uint8(125+60*np.sin(u/15)+54*np.cos(v/8))

    def test_alignment(self):
        target = cv2.resize(self.a[81:161,75:203],(8,5),interpolation=cv2.INTER_AREA)
        _,p,start,end = fit(self.a,target,(72,84))
        self.assertLess(end,start)
        self.assertGreater(p[0],0)
        self.assertLess(p[1],0)

    def test_constant(self):
        _,p,start,end = fit(np.zeros_like(self.a),np.zeros((5,8)),(64,64))
        self.assertEqual(start,end)
        self.assertFalse(p.any())

    def test_replay(self):
        obs = np.full((32,32,3),128,'u1')
        prior = np.full((512,512,3),128,'u1')
        pics,_ = proposals(obs,prior,self.a[None],[(0,1,0,0)]*3,(0,.85))
        np.testing.assert_array_equal(pics[0],prior)
        self.assertTrue(camera_for(obs).contains(obs,pics[1]))
        self.assertFalse(np.array_equal(*pics))

    def test_duplicates(self):
        pic = np.full((512,512,3),128,'u1')
        self.assertEqual(shortlist([pic]*3,[1,1,1],[.8,.95,.75]),[1])
        self.assertEqual(shortlist([pic],[0],[1]),[])