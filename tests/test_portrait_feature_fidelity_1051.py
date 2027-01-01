import unittest

import cv2
import numpy as np

from portrait_feature_fidelity_1051 import (
    bank, camera_for, checks, closed_view, exact_screen, fit_line, phase_input,
    symmetric_gradient,
)
from portrait_pose_control_1012 import describe


class FidelityTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(1051)
        self.a = self.rng.integers(0,256,(512,512,3),dtype='uint8')
        self.valid = np.ones((512,512),'f')

    def test_symmetry_and_identity(self):
        x = describe(self.a,self.valid)
        y = describe(cv2.GaussianBlur(self.a,(0,0),2.),self.valid)
        np.testing.assert_allclose(symmetric_gradient(x,y),symmetric_gradient(y,x))
        np.testing.assert_allclose(symmetric_gradient(x,x),1.,atol=1.e-5)
        self.assertTrue(checks(x,x,.99)['guarded'])
        self.assertFalse(checks(x,x,.2)['guarded'])

    def test_invalid_area(self):
        x = describe(self.a,self.valid*0)
        self.assertIsNone(symmetric_gradient(x,x))
        with self.assertRaises(ValueError):
            camera_for(self.a)

    def test_exact(self):
        obs = cv2.resize(self.a,(32,32))
        cam = camera_for(obs)
        for x in bank(obs,lambda z:z):
            self.assertTrue(cam.contains(obs,x))
        with self.assertRaises(ValueError):
            phase_input(obs,2)
        with self.assertRaises(ValueError):
            exact_screen(obs,[self.a],None,None)

    def test_lid(self):
        obs = np.full((64,64,3),125,'uint8')
        obs[30,21:28]=70
        self.assertGreater(fit_line(obs,193,240)[3],0.)
        self.assertTrue(camera_for(obs).contains(obs,closed_view(obs,lambda x:x)))

    def test_flat_block_regression(self):
        from portrait_feature_fidelity_1051 import fit_blocks,refine_blocks
        obs = np.full((64,64,3),120,'uint8')
        target = np.full_like(self.a,120)
        w = fit_blocks([(obs,target)])
        np.testing.assert_array_equal(refine_blocks(obs,target,w),np.stack([target]*3))
        with self.assertRaises(ValueError):
            fit_blocks([])

    def test_edge_mix_replays(self):
        from portrait_feature_fidelity_1051 import edge_mix
        obs = cv2.resize(self.a,(64,64),interpolation=cv2.INTER_AREA)
        pics = edge_mix(obs,self.a,np.zeros((192,64),'f'))
        self.assertEqual(pics.shape,(3,512,512,3))
        self.assertTrue(all(camera_for(obs).contains(obs,x)for x in pics))