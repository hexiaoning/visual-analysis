import unittest
import numpy as np
from portrait_curve_replay_1196 import candidates, features, recover, simulate, train, predict


class CurveReplay(unittest.TestCase):
    def test_simulator(self):
        for robust in (True,False):
            x,y = simulate(np.random.default_rng(41),16,robust)
            self.assertEqual(x.shape,(16,125))
            self.assertTrue(np.isfinite(x).all())
            self.assertTrue(np.all(x[:,62]==0.))
            self.assertEqual(y.shape,(16,1))
            params = train(steps=3,robust=robust)
            self.assertTrue(np.isfinite(predict(x,params)).all())

    def test_reject_no_frame(self):
        raw = np.full((512,512,3),100,np.uint8)
        def parse(x):
            return np.zeros((1,19,512,512),'f')
        images,report = candidates(raw,None,lambda x:x,parse,None)
        self.assertEqual(images,[])
        self.assertIsNone(report)

    def test_bad_motion(self):
        raw = np.zeros((512,512,3),'u1')
        for width,d in [(0,[1,0]),(30,[1,1]),(30,[np.nan,0])]:
            with self.assertRaises(ValueError):
                recover(raw,None,width,d)

    def test_brightness(self):
        x = np.arange(125,dtype='f')[None,:]
        np.testing.assert_array_equal(features(x)[0],features(x+60)[0])

    def test_flip_uses_same_preprocessing(self):
        from unittest.mock import patch
        raw = np.zeros((512,512,3),'u1')
        base = raw.copy()
        base[:,0] = 255
        seen = []
        def decode(x):
            seen.append(x.copy())
            return x
        def parse(x):
            return np.zeros((1,19,512,512),'f')
        with patch("portrait_camera_979.condition",return_value=base) as prepare, \
             patch("portrait_rim_evidence_1187.verify",return_value={"supported":True}):
            images,_ = candidates(raw,None,decode,parse,None)
        self.assertEqual(images,[])
        self.assertEqual(prepare.call_count,1)
        self.assertEqual(len(seen),2)
        np.testing.assert_array_equal(seen[1],base[:,::-1])