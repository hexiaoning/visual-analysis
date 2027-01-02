import unittest
import numpy as np
import cv2
from portrait_rim_1186 import fit,curves,layer,restore


class RimTests(unittest.TestCase):
    def setUp(self):
        cv2.setNumThreads(1)
        self.params = np.float32([246,241,14,51,53,29,30,0,.04,-.04,.02])

    def test_no_contrast(self):
        self.assertEqual(fit(np.full((512,512,3),90,'u1')),[])

    def test_contours(self):
        x,y = curves(self.params[None])
        self.assertEqual(x.shape,(1,160))
        self.assertLess(x[0,:80].max(),x[0,80:].min())
        self.assertLess(abs(y.mean()-241),.1)

    def test_replay(self):
        lens = layer(self.params,5)
        truth = 145-40*lens
        obs = cv2.blur(truth,(25,1))
        x = np.repeat(np.rint(obs).astype('u1')[...,None],3,2)
        rec,info = restore(x,self.params)
        self.assertEqual(info['slope'],0)
        self.assertLess(np.mean(abs(rec[...,0]-truth)),np.mean(abs(obs-truth)))
        self.assertEqual(rec.dtype,np.uint8)

    def test_validation(self):
        with self.assertRaises(ValueError):
            fit(np.zeros((512,512,3),'f'))
        with self.assertRaises(ValueError):
            curves(np.full((1,11),np.nan))