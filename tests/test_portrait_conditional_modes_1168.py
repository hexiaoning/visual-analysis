import unittest
import numpy as np
from portrait_conditional_modes_1168 import WINDOWS, register, build, render, camera_for


class ConditionalModes(unittest.TestCase):
    def test_registration(self):
        x = np.random.default_rng(33).standard_normal((320,384),dtype='f')
        shifted = np.roll(x,(3,-4),axis=(0,1))
        for box in WINDOWS:
            self.assertEqual(register(shifted,x,box),(-4,3))

    def test_flat(self):
        self.assertFalse(build(np.zeros((3,320,384),'u1'),[0],3).any())

    def test_replay(self):
        x = np.random.default_rng(13).integers(256,size=(320,384),dtype='u1')
        lib = np.stack([x,np.roll(x,(2,-3),axis=(0,1))])
        means = build(lib,[0],2)
        self.assertGreater(means[1].std(),means[0].std())
        for n in (32,64):
            obs = np.full((n,n,3),128,'u1')
            pic = np.full((512,512,3),128,'u1')
            for z in render(obs,pic,means[:,0]):
                self.assertTrue(camera_for(obs).contains(obs,z))

    def test_invalid(self):
        with self.assertRaises(ValueError):
            build(np.zeros((1,320,384),'u1'),[1],1)

    def test_recover(self):
        from portrait_conditional_modes_1168 import recover
        obs = np.full((64,64,3),128,'u1')
        x = np.full((512,512,3),128,'u1')
        np.testing.assert_array_equal(recover(obs,x,x),x)
        with self.assertRaises(ValueError):
            recover(obs,x,np.zeros_like(x))

    def test_enhance(self):
        from portrait_conditional_modes_1168 import enhance
        obs = np.full((64,64,3),128,'u1')
        cam = camera_for(obs)
        x = np.random.default_rng(5).integers(256,size=(512,512,3),dtype='u1')
        y = cam.project_smooth(obs,x)
        self.assertTrue(cam.contains(obs,enhance(obs,y)))