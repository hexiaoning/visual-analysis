import unittest
import numpy as np
from portrait_attribute_1150 import attributes, learn, masks, steer, weights


class Attributes(unittest.TestCase):
    def setUp(self):
        self.a=np.array([[1,1],[1,-1],[-1,1],[-1,-1]])

    def test_separation(self):
        t=weights(self.a)@self.a
        np.testing.assert_allclose(t[0],0)
        np.testing.assert_allclose(t[1:],np.eye(2)/1.18,atol=1e-6)

    def test_constant(self):
        np.testing.assert_array_equal(attributes(np.zeros((512,512,3),np.uint8)),0)
        self.assertFalse(weights(np.ones((4,2)))[1:].any())

    def test_stream(self):
        values=([np.full((1,2),a+b*2)]*9 for a,b in self.a)
        target=learn(self.a,values)
        np.testing.assert_allclose(target[2][:,0,0],[0,1/1.18,2/1.18],atol=1e-6)

    def test_invalid(self):
        with self.assertRaises(ValueError):
            learn(self.a,[])
        with self.assertRaises(ValueError):
            weights(np.array([[1,np.nan]]*4))

    def test_locality(self):
        a,b=masks(64)
        self.assertGreater(a[29,32],.95)
        self.assertLess(b[29,32],.01)
        features=[np.zeros((1,16,512),'f')]+[np.zeros((1,1,64,64),'f')]*14
        trained=[np.stack([x,x+1,x+1]) for x in features[:9]]
        out=steer(features,trained,1,-1)
        self.assertGreater(out[7][0,0,29,32],.9)
        self.assertLess(out[7][0,0,46,32],-.9)
        self.assertIs(out[-1],features[-1])
        self.assertFalse(any(x.any() for x in features))