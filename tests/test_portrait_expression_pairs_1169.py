import unittest
import numpy as np
from portrait_expression_pairs_1169 import maps, render, coordinates, velocity, camera_for


class Expressions(unittest.TestCase):
    def test_no_folding(self):
        for coords in maps():
            dy,dx = np.gradient(coords,axis=(0,1))
            self.assertGreater((dx[:,:,0]*dy[:,:,1]-dy[:,:,0]*dx[:,:,1]).min(),0)

    def test_zero(self):
        pic = np.random.default_rng(29).integers(256,size=(512,512,3),dtype='u1')
        obs = camera_for(np.zeros((64,64,3),'u1')).forward(pic)
        np.testing.assert_array_equal(render(obs,pic,coordinates(velocity(0,0,0,0))),pic)

    def test_consistency(self):
        pic = np.random.default_rng(41).integers(256,size=(512,512,3),dtype='u1')
        for n in [32,64]:
            cam = camera_for(np.zeros((n,n,3),'u1'))
            obs = cam.forward(pic)
            candidate = render(obs,pic,maps()[0])
            self.assertTrue(cam.contains(obs,candidate))
            self.assertFalse(np.array_equal(candidate,pic))

    def test_invalid(self):
        with self.assertRaises(ValueError):
            velocity(0,np.nan,0,0)
        with self.assertRaises(ValueError):
            coordinates(np.zeros((20,20)))

    def test_independent(self):
        from portrait_expression_pairs_1169 import directional_maps, independent
        fields = directional_maps()
        self.assertEqual(len(fields),16)
        # Within a fixed left-eye direction the right eye still moves.
        self.assertLess(np.max(abs(fields[0][90,135]-fields[1][90,135])),.02)
        self.assertGreater(np.linalg.norm(fields[0][90,260]-fields[1][90,260]),4.)
        with self.assertRaises(ValueError):
            independent([1,2])