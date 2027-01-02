import unittest
import cv2
import numpy as np
from portrait_local_optics_1153 import solve,screen_guard,edge_variants
from portrait_preimage import BlockMeanCamera


class LocalOpticsTests(unittest.TestCase):
    def test_invalid(self):
        with self.assertRaises(ValueError):
            solve(np.zeros((15,15,3),'uint8'),np.zeros((512,512,3),'uint8'))

    def test_preserve_flat(self):
        a = np.full((512,512,3),133,'uint8')
        x,m = solve(a,a)
        np.testing.assert_array_equal(x,133)
        self.assertTrue(np.isfinite(m).all())

    def test_replay(self):
        cam = BlockMeanCamera(16)
        a = np.random.default_rng(42).integers(0,256,(512,512,3),dtype=np.uint8)
        b = cam.forward(a)
        x,m = solve(b,np.roll(a,9,axis=0))
        self.assertTrue(all(cam.contains(b,t) for t in x))
        np.testing.assert_allclose(m,16.,atol=1.e-5)

    def test_local_blur(self):
        a = np.random.default_rng(72).integers(0,256,(512,512,3),dtype=np.uint8)
        b = cv2.GaussianBlur(a,(0,0),1.5)
        b[:,256:] = cv2.GaussianBlur(a,(0,0),5.5)[:,256:]
        _,m = solve(b,a)
        self.assertGreater(m[:,340:].mean(),m[:,:180].mean()+1)

    def test_unsupported_grid(self):
        a = np.full((512,512,3),130,'uint8')
        grid = a.copy()
        grid[::2] = 190
        np.testing.assert_array_equal(screen_guard(grid,a,grid),a)
        np.testing.assert_array_equal(edge_variants(a),130)

    def test_limit(self):
        rng = np.random.default_rng(88)
        pic = rng.integers(0,256,(512,512,3),dtype=np.uint8)
        out = screen_guard(pic,pic,255-pic)
        self.assertLessEqual(abs(pic.astype(float)-out).max(),12)