import unittest
import numpy as np
from portrait_blind_pairs_1166 import bank,merge,camera_for


class CrossView(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(22)
        self.a,self.b = rng.integers(0,256,(2,512,512,3),dtype='u1')

    def test_replay(self):
        for n in (32,64):
            cam = camera_for(np.full((n,n,3),128,'u1'))
            obs = cam.forward(self.a)
            pics = bank(obs,self.a,self.b)
            self.assertEqual(len(pics),7)
            self.assertTrue(all(cam.contains(obs,x) for x in pics))
            np.testing.assert_array_equal(pics[0],self.a)

    def test_constant(self):
        obs = np.full((64,64,3),128,'u1')
        a = np.full_like(self.a,128)
        for pic in bank(obs,a,a):
            np.testing.assert_array_equal(pic,a)

    def test_reject(self):
        with self.assertRaises(ValueError):
            merge(np.zeros((32,32,3),'u1'),self.a,self.b)

    def test_priority(self):
        from portrait_blind_pairs_1166 import select
        pics = [self.a]*7
        vectors = np.ones((7,1))
        for n,expected in [(32,1),(64,3)]:
            obs = np.full((n,n,3),128,'u1')
            self.assertEqual(select(obs,pics,[1]*7,vectors),[expected])
        self.assertEqual(select(obs,pics,[1,1,1,.1,1,1,1],vectors),[1])
        self.assertEqual(select(obs,pics,[0]*7,vectors),[])