import unittest
import numpy as np
from portrait_joint_registration_1190 import likelihood, sample, render, generate, transfer


class JointRegistration(unittest.TestCase):
    def test_known_offset(self):
        a = np.random.default_rng(3).integers(0,256,(512,512,3),dtype='u1')
        b = np.roll(a,(2,-4),(0,1))
        scores = likelihood(a,b)
        paths = sample(scores,3,seed=4)
        np.testing.assert_array_equal(paths,sample(scores,3,seed=4))
        np.testing.assert_allclose(paths.mean((0,1,2)),[-4,2],atol=.1)
        self.assertLessEqual(np.max(np.abs(paths-[-4,2])),1)
        concentrated = sample(1.8*scores,3,seed=4)
        self.assertGreater(((concentrated==[-4,2]).all(-1)).mean(),.9)
        transposed = sample(scores.swapaxes(0,1),3,seed=4,vertical=True)
        np.testing.assert_array_equal(paths,transposed.swapaxes(1,2))

    def test_flat(self):
        a = np.full((512,512,3),102,'u1')
        out = generate(a,a,1)
        self.assertEqual(out.shape,(3,512,512,3))
        self.assertTrue((out==102).all())
        self.assertTrue((transfer(a,a,a)==102).all())

    def test_invalid(self):
        a = np.zeros((512,512,3),'u1')
        with self.assertRaises(ValueError):
            sample(np.zeros((13,13,4,4)),3)
        with self.assertRaises(ValueError):
            sample(np.full((13,13,3,3),np.nan),1)
        with self.assertRaises(ValueError):
            render(a,a,np.full((13,13,2),17))
        with self.assertRaises(ValueError):
            likelihood(a[1:],a)