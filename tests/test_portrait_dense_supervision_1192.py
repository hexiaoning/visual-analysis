import unittest

import numpy as np
from portrait_dense_supervision_1192 import generate, gates, fit_one, warp, registration, decoded


class DenseSupervision(unittest.TestCase):
    def setUp(self):
        self.q = np.full((512,512,3),112,'u1')

    def test_flat(self):
        self.assertTrue(np.all(gates(self.q[:,:,0].astype('f'))[:,:,-1]==1))
        a=generate(self.q,np.zeros((4,5,36)))
        self.assertEqual(a.shape,(14,512,512,3))
        np.testing.assert_array_equal(a,112)

    def test_direction(self):
        self.q[:,257:]=212
        g=gates(self.q[:,:,0].astype('f'))
        np.testing.assert_allclose(g.sum(2),1.,atol=1e-6)
        self.assertGreater(g[256,256,0],g[256,256,1])

    def test_registration(self):
        q=np.random.default_rng(7).integers(0,256,self.q.shape,dtype='u1')
        target=np.roll(q,4,axis=1)
        field=registration(q,target)
        np.testing.assert_allclose(np.median(field[64:-64,64:-64],axis=(0,1)),[4,0],atol=.6)
        delta=warp(target,field).astype(float)-q
        self.assertLess(np.mean(np.abs(delta[64:-64,64:-64])),40)

    def test_invalid(self):
        with self.assertRaises(ValueError):
            generate(self.q,np.full((4,5,36),np.nan))
        with self.assertRaises(ValueError):
            warp(self.q,np.zeros((100,100,2)))
        with self.assertRaises(ValueError):
            fit_one(self.q,np.stack([self.q]*4),np.zeros((512,512),bool))

    def test_decode_count(self):
        calls=[]
        def render(pic):
            calls.append(pic.shape)
            return pic
        z=decoded(self.q,np.zeros((4,5,36)),render)
        self.assertEqual(len(calls),4)
        self.assertEqual(z.shape,(4,512,512,3))
        np.testing.assert_array_equal(z,np.stack([z[0]]*4))

    def test_replay_order_respects_distinctness_and_clear_gate(self):
        from portrait_dense_supervision_1192 import replay_first
        row=dict(clear=True,feature=.85,eye=.9,train=.9,raw_eye=.91,raw_other=.82,
                 match=.87,clarity=4.,detector=.98,inner=[.91]*4,periodicity=.01)
        rows=[row,dict(row,match=.96,clarity=.2),dict(row,match=.99,clear=False)]
        self.assertEqual(replay_first(dict(rows=rows,links=[])),[1])
        self.assertEqual(replay_first(dict(rows=rows,links=[[0,1]])),[1,0])
        self.assertEqual(replay_first(dict(rows=[rows[2]],links=[])),[])

    def test_train_finite_and_shared_motion(self):
        self.q[205:265,150:330]=30
        data=np.stack([self.q]*4)
        bank,stats=fit_one(self.q,data,np.ones((512,512),bool))
        self.assertEqual(bank.shape,(3,4,5,36))
        self.assertTrue(np.isfinite(bank).all())
        np.testing.assert_allclose(bank[1],bank[2])
        self.assertLess(stats[1],.1)

    def test_missing_eyes(self):
        from portrait_dense_supervision_1192 import visible_regions,select_visible
        m = np.ones((512,512),'f')
        self.assertEqual(visible_regions(m),[1.]*4)
        m[:245] = 0.
        self.assertGreater(m.mean(),.5)
        self.assertLess(max(visible_regions(m)[:2]),.5)
        self.assertEqual(select_visible({},m),[])
        m[0,0]=np.nan
        with self.assertRaises(ValueError):
            visible_regions(m)