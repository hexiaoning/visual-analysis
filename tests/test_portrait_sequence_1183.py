import unittest
import cv2
import numpy as np
from portrait_sequence_1183 import shifted_sequence,predict,stabilize,alternatives


class SequenceTests(unittest.TestCase):
    def setUp(self):
        cv2.setNumThreads(1)
        self.raw = np.random.default_rng(183).integers(0,256,(512,512,3),dtype='u1')

    def test_stabilize(self):
        frames = np.stack([np.roll(self.raw,(t,2*t),(0,1)) for t in range(-3,4)])
        z,path = stabilize(self.raw,frames)
        np.testing.assert_allclose(path[-1]-path[0],[12,6],atol=.1)
        self.assertLess(np.mean(abs(z[:,100:400,100:400].astype('f')-
                                    self.raw[100:400,100:400])),1.)

    def test_static(self):
        x = np.full_like(self.raw,101)
        z,path = alternatives(x,np.stack([x]*7))
        self.assertEqual(z.shape,(11,*x.shape))
        self.assertTrue(np.all(z==101))
        self.assertTrue(np.isfinite(path).all())

    def test_input_scales(self):
        seen = []
        def decode(x):
            seen.append(x.shape[0])
            return np.stack([x]*7)
        x = self.raw[:448,:448]
        z,p = predict(x,np.eye(2,3),decode)
        self.assertEqual(seen,[448,240])
        self.assertEqual(z.shape,(22,512,512,3))
        self.assertEqual(p.shape,(2,7,2))

    def test_reject(self):
        with self.assertRaises(ValueError):
            predict(self.raw,np.eye(2,3),lambda x:x)

    def test_phase_reversal(self):
        from unittest.mock import patch
        n = 0
        def simulate(raw,views):
            nonlocal n
            n += 1
            fixed = np.stack([np.full_like(raw,k*20+40) for k in range(7)])
            path = np.stack([np.arange(7),np.zeros(7)],1)
            return (fixed,path) if n==1 else (fixed[::-1],path[::-1])
        with patch('portrait_sequence_1183.stabilize',side_effect=simulate):
            out,p = shifted_sequence(np.full_like(self.raw,100),lambda x:np.stack([x]*7))
        np.testing.assert_array_equal(out[:,200,200,0],np.arange(7)*20+40)
        self.assertTrue((p[:,-1,0]==6).all())