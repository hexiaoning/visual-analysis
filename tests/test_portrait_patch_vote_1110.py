import unittest
import numpy as np
from portrait_patch_vote_1110 import route, rank_details, fit, sample, render, reconstruct


class PatchVote(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(12)
        self.a = self.rng.integers(0,256,(5,512,512),'uint8')
        self.valid = np.ones((512,512),'f')

    def test_fit(self):
        f = sample(self.a,self.valid,self.rng,256)
        model = fit(*f,classes=2)
        for op in model[2]:
            ev = np.linalg.eigvalsh(op)
            self.assertGreaterEqual(ev.min(),-1.e-5)
            self.assertLessEqual(ev.max(),1.00001)
        swapped = fit(f[0],f[1],f[2][:,::-1],classes=2)
        for a,b in zip(model,swapped):
            np.testing.assert_allclose(a,b,atol=.0001)

    def test_identity_projection(self):
        model = np.zeros((1,18)),np.zeros((1,144,144)),np.eye(144)[None]
        src = np.repeat(self.a[...,None],3,axis=3)
        self.valid[200:256] = 0
        out = render(src[0],src[1:3],self.valid,model)
        np.testing.assert_array_equal(out[2:4],src[1:3])
        for views in np.split(out,3):
            np.testing.assert_array_equal(views[:,200:256],src[1:3,200:256])

    def test_flat(self):
        a = np.full_like(self.a,152)
        model = fit(*sample(a,self.valid,self.rng,128),classes=2)
        mean,dev,_ = reconstruct(a[0],a[1:],self.valid,model)
        self.assertLess(np.max(np.abs(mean)),.001)
        self.assertLess(np.max(np.abs(dev)),.001)

    def test_support(self):
        with self.assertRaises(ValueError):
            sample(self.a,self.valid*0,self.rng)
        with self.assertRaises(ValueError):
            sample(self.a[:2],self.valid,self.rng)

    def test_one_per_source(self):
        row = dict(clear=True, detector=.92, eye=.9, train=.91)
        pics = np.zeros((16,512,512,3),'uint8')
        b = dict(rows=[row]*16,links=[(0,4),(0,1)])
        self.assertEqual(rank_details(pics,b),[0,1])
        b['links'] = [(0,4)]
        self.assertEqual(len(rank_details(pics,b)),1)

    def test_clear_route_and_fallback(self):
        pics = np.zeros((16,512,512,3),'uint8')
        rows = [dict(clear=True, detector=.92, eye=.9, train=.91) for _ in pics]
        rows[7]['eye'] = 1.
        screen = dict(rows=rows,links=[])
        calibration = -np.ones(9),np.ones(9)
        self.assertEqual(route(pics[0],pics,screen,calibration),[0])
        self.assertEqual(route(pics[0],pics,screen,(np.ones(9),np.ones(9))),[7])
        for r in rows[:4]:
            r['clear'] = False
        self.assertEqual(route(pics[0],pics,screen,calibration),[7])