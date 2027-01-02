import unittest
import numpy as np
from portrait_frozen_exposure_1112 import anchored, sensor_mix, balance,coverage,design,draw,fit_energy


class FrozenExposure(unittest.TestCase):
    def test_split(self):
        previous = draw([])
        names = draw(previous)
        self.assertEqual(len(set(names)),12)
        self.assertEqual(names,draw(previous))
        for x in names:
            for y in previous+names:
                if x!=y and x[:-8]==y[:-8]:
                    self.assertGreaterEqual(abs(int(x[-8:-4])-int(y[-8:-4])),125)

    def test_multiple_uses(self):
        ok = dict(old=True,local=[True]*4)
        weak = dict(old=True,local=[True,False,True,True])
        no = dict(old=False,local=[True]*4)
        rows=[[ok,no],[weak,weak]]
        self.assertEqual(coverage(rows,[(0,1)],[0]),[2,0,1])
        self.assertEqual(coverage(rows,[(0,1)],[0,1]),[2,1,1])
        self.assertEqual(coverage(rows,[(0,1)],[]),[0,0,0])

    def test_outside(self):
        rng=np.random.default_rng(1112)
        a=rng.integers(0,256,(512,512,3),'uint8')
        mask=np.ones(a.shape[:2],'f')
        mask[:210]=0
        out=balance(a,a,mask,np.ones((12,4)))
        np.testing.assert_array_equal(out[:210],a[:210])
        self.assertLessEqual(np.max(np.abs(out.astype(int)-a)),16)

    def test_flat(self):
        frames=np.full((5,512,512),127,'uint8')
        valid=np.ones((512,512),'f')
        model=fit_energy([(frames,valid)])
        raw=np.repeat(frames[0,...,None],3,2)
        np.testing.assert_array_equal(balance(raw,raw,valid,model),raw)
        with self.assertRaises(ValueError):
            design(np.ones((4,3)))

    def test_sample_density(self):
        a = np.full((512,512,3),80,'uint8')
        mask = np.ones(a.shape[:2],'f')
        mask[:80] = 0
        mat = np.eye(2,3)
        for scale in (1.,2.,4.):
            out = sensor_mix(a,a+40,mask,mat*scale)
            np.testing.assert_array_equal(out[:80],a[:80])
            np.testing.assert_array_equal(out[80:],120 if scale<=2 else 90)
        with self.assertRaises(ValueError):
            sensor_mix(a,a,mask,mat*0)

    def test_anchor(self):
        from unittest.mock import patch
        b = dict(links=[(0,1),(1,2),(2,3)],rows=[dict(train=.9,eye=.9)]*4)
        q = np.zeros((512,512,3),'uint8')
        with patch('portrait_exposure_replay_1038.screen',return_value=b):
            self.assertEqual(anchored(q,q,[q]*3,None,None)[0],[0,1])