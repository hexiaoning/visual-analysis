import unittest

import numpy as np
from portrait_contour_budget_1191 import basis, fit, predict, balance


class TestContourBank(unittest.TestCase):
    def setUp(self):
        self.q = np.full((512,512,3),104,'u1')
        self.refs = np.stack([self.q]*4)
        self.mask = np.ones((512,512),bool)

    def test_flat(self):
        w = fit(self.q,self.refs,self.mask)
        self.assertEqual(w.shape,(4,36))
        p = predict(self.q,w)
        self.assertEqual(p.shape,(14,512,512,3))
        self.assertTrue((p==104).all())
        self.assertTrue((balance(self.q,p[0])==104).all())

    def test_border(self):
        a = self.q[:,:,0].astype('f')
        a[:,0] = 220
        b = list(basis(a))
        self.assertEqual(len(b),36)
        self.assertTrue(all(np.abs(t[:,-10:]).max()<.001 for t in b))

    def test_known_edge(self):
        self.q[:,251:261]=20
        refs=np.stack([np.roll(self.q,d,1) for d in (-4,-2,2,4)])
        w=fit(self.q,refs,self.mask)
        p=predict(self.q,w)
        locations=np.argmin(p[:,300,:,0],axis=1)
        self.assertGreater(np.ptp(locations),3)
        np.testing.assert_array_equal(w[::-1],fit(self.q,refs[::-1],self.mask))

    def test_invalid(self):
        with self.assertRaises(ValueError):
            fit(self.q,self.refs,~self.mask)
        with self.assertRaises(ValueError):
            fit(self.q,self.refs[:3],self.mask)
        with self.assertRaises(ValueError):
            predict(self.q,np.full((4,36),np.nan))