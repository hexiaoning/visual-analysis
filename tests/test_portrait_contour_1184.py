import unittest
import numpy as np
from portrait_contour_1184 import constraints,correct,dense


class ContourTests(unittest.TestCase):
    def test_translation(self):
        x = np.random.default_rng(184).normal(80,30,(512,512)).astype('f')
        delta = constraints(x,np.roll(x,(2,-5),(0,1)))
        np.testing.assert_allclose(np.median(delta[140:370,140:370],(0,1)),[-5,2],atol=.3)

    def test_flat(self):
        x = np.full((512,512,3),110,'u1')
        bank,flow = correct(x,np.stack([x]*7))
        self.assertEqual(bank.shape,(6,512,512,3))
        self.assertFalse(flow.any())
        self.assertTrue(np.all(bank==110))

    def test_reversal(self):
        a = np.random.default_rng(184).integers(0,256,(512,512,3),'u1')
        seq = np.stack([np.roll(a,i,1) for i in range(-3,4)])
        bank,_ = correct(a,seq)
        reverse,_ = correct(a,seq[::-1])
        np.testing.assert_array_equal(reverse,bank[[4,5,2,3,0,1]])

    def test_invalid(self):
        with self.assertRaises(ValueError):
            correct(np.zeros((512,512,3),'u1'),np.zeros((6,512,512,3),'u1'))

    def test_dense_static(self):
        x = np.full((512,512,3),127,'u1')
        bank = dense(x,np.stack([x]*7))
        self.assertEqual(bank.shape,(10,512,512,3))
        self.assertTrue(np.all(bank==127))