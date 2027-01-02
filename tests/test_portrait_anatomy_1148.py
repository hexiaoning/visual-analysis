import unittest
import numpy as np
from portrait_anatomy_1148 import Anatomy
from portrait_preimage import BlockMeanCamera


class AnatomyTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(17)
        self.train = rng.integers(0,256,(4,288,320),dtype=np.uint8)
        self.model = Anatomy(self.train)
        self.prior = np.full((512,512,3),128,np.uint8)
        self.obs = np.full((32,32,3),128,np.uint8)

    def test_exact_and_local(self):
        bank = self.model.generate(self.obs,self.prior,3,geometry=False)
        self.assertEqual(len(bank),4)
        for x in bank:
            self.assertTrue(BlockMeanCamera(16).contains(self.obs,x))
            np.testing.assert_array_equal(x[:160],self.prior[:160])
        self.assertFalse(np.array_equal(bank[1],bank[2]))
        np.testing.assert_array_equal(self.prior,128)

    def test_phase(self):
        for k,(dy,dx) in enumerate(self.model.offsets):
            table,center,scale = self.model.tables[0]
            j = k*4+2
            actual = (table[j]*scale[j]+center[j]).reshape(5,16)
            raw = self.train[2,32+dy:112+dy,32+dx:288+dx]
            expected = raw.reshape(5,16,16,16).mean((1,3))
            np.testing.assert_allclose(actual,expected,atol=.0001)

    def test_saturated(self):
        self.obs[:]=255
        self.prior[:]=255
        for x in self.model.generate(self.obs,self.prior,1):
            self.assertTrue(BlockMeanCamera(16).contains(self.obs,x))

    def test_invalid(self):
        with self.assertRaises(ValueError):
            Anatomy(self.train[:0])
        for n in (0,5):
            with self.assertRaises(ValueError):
                self.model.generate(self.obs,self.prior,n)
        with self.assertRaises(ValueError):
            self.model.generate(self.obs[:16],self.prior)

    def test_constant_geometry_cannot_copy_texture(self):
        bank = self.model.generate(self.obs,self.prior,2)
        np.testing.assert_array_equal(bank,128)