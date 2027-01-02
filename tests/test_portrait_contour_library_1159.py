import unittest
import numpy as np
from portrait_contour_library_1159 import addresses, transfer, camera_for


class ContourLibrary(unittest.TestCase):
    def setUp(self):
        self.lib = np.random.default_rng(22).integers(0, 256, (6,320,384), dtype='u1')
        self.pic = np.zeros((512,512,3), 'u1')
        self.pic[128:448,64:448] = self.lib[3,:,:,None]
        self.cam = camera_for(np.zeros((32,32,3),'u1'))
        self.obs = self.cam.forward(self.pic)

    def test_mirror(self):
        flipped = self.obs[:,::-1].copy()
        a,b = addresses(self.lib, [self.obs, flipped], 4)
        for region in range(3):
            self.assertEqual(a[region][0], (3,0,0,0))
            self.assertEqual(b[region][0], (3,1,0,0))
            self.assertEqual(len(set(x[0] for x in b[region])), 4)
        self.assertEqual(b, addresses(self.lib, [flipped], 4)[0])

    def test_subcell(self):
        pic = np.roll(self.pic, (-4,8), axis=(0,1))
        for region in addresses(self.lib, [self.cam.forward(pic)], 1)[0]:
            self.assertEqual(region[0], (3,0,-8,4))

    def test_replay(self):
        codes = [(1,0,-8,8),(2,1,8,0),(5,1,-4,-8)]
        x = transfer(self.obs, self.pic, self.lib, codes, .57)
        self.assertTrue(self.cam.contains(self.obs,x))
        self.assertFalse(np.array_equal(x, self.pic))
        self.assertTrue(np.array_equal(transfer(self.obs,self.pic,self.lib,codes,0),self.pic))

    def test_invalid(self):
        with self.assertRaises(ValueError):
            addresses(self.lib, [self.obs], 7)

    def test_cartesian(self):
        from portrait_contour_library_1159 import compose
        from portrait_patch_posterior_1142 import patches
        pool = [self.cam.project_smooth(self.obs,np.roll(self.pic,k,axis=1)) for k in (3,7,11)]
        mixed = compose(self.obs,self.pic,pool)
        self.assertTrue(self.cam.contains(self.obs,mixed))
        for j,code in enumerate(patches(mixed)):
            np.testing.assert_array_equal(code,patches(pool[j])[j])
        with self.assertRaises(ValueError):
            compose(self.obs,self.pic,[np.zeros_like(self.pic)]*3)