import unittest
import numpy as np

from portrait_local_shutter_1062 import hypotheses, select_variants
from portrait_equal_exposure import expose


class LocalShutterTest(unittest.TestCase):
    def test_two_orders(self):
        x = np.random.default_rng(62).integers(0,256,(512,512,3),dtype=np.uint8)
        y = x.copy()
        y[180:300] = np.roll(x[180:300],13,axis=1)
        y[310:430] = np.roll(x[310:430],-17,axis=1)
        obs = expose(x,y)
        for opts in ({},dict(damp=True),dict(local=True)):
            a,m = hypotheses(obs,**opts)
            self.assertEqual(len(a),4)
            self.assertEqual([abs(s[0]) for s in m],[13,17])
            for j in range(4):
                np.testing.assert_array_equal(expose(a[j],a[3-j]),obs)
        a[0,0,0] ^= 128
        with self.assertRaises(ValueError):
            select_variants(obs,a,dict(rows=[{}]*4))

    def test_stationary_and_grid(self):
        x = np.zeros((512,512,3),np.uint8)
        self.assertEqual(len(hypotheses(x)[0]),1)
        x[::4] = 200
        x[:,::4] = 128
        self.assertEqual(len(hypotheses(x)[0]),1)

    def test_invalid(self):
        with self.assertRaises(ValueError):
            hypotheses(np.zeros((64,64,3),np.uint8))