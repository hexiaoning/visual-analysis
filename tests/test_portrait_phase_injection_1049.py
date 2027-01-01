import unittest
import numpy as np

from portrait_phase_injection_1049 import contract, extend, protect_features, transfer


class PhaseTests(unittest.TestCase):
    def test_constant(self):
        a = np.full((64, 64, 3), 123, 'f')
        np.testing.assert_allclose(contract(a, 2.), a)
        for band in transfer(a, a):
            self.assertLess(np.max(np.abs(band)), .001)

    def test_step_steepens(self):
        a = 100 + 40*np.tanh((np.arange(64)-31.5)/4.)
        img = np.tile(a[None,:,None], (64, 1, 3)).astype('f')
        b = contract(img, 2.)
        self.assertGreater(b[32,33,0], img[32,33,0])
        np.testing.assert_allclose(b+b[:,::-1], 200, atol=.01)
        with self.assertRaises(ValueError):
            contract(img, 0.)

    def test_only_clique(self):
        item = dict(clear=True, detector=.7, eye=.8, train=.85)
        r = dict(rows=[item]*4, links=[[0,1],[0,2],[1,2],[0,3]])
        self.assertEqual(extend(r, 2), [0,1,2])
        r['rows'][2] = dict(item,clear=False)
        self.assertEqual(extend(r, 2), [0,1])

    def test_preserve_constant_and_shape(self):
        a = np.full((512,512,3), 127, 'uint8')
        b = np.stack([a]*6)
        np.testing.assert_array_equal(protect_features(a,b),b)
        with self.assertRaises(ValueError):
            protect_features(a[1:],b)

    def test_route(self):
        from portrait_phase_injection_1049 import route
        r = dict(clear=True, detector=.7, eye=.8, train=.8, edge=1.)
        rec = dict(rows=[r, dict(r,eye=.9), dict(r,eye=.99,edge=.6)],
                   count=1, margin=.3, screen=False)
        self.assertEqual(route(rec), [1])
        self.assertEqual(route(dict(rec,screen=True)), [0])
        self.assertEqual(route(dict(rec,margin=2.)), [0])
        self.assertEqual(route(dict(rec,count=2)), [0,1])