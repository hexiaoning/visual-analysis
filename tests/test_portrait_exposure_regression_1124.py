import unittest
import numpy as np
from portrait_exposure_regression_1124 import design, moments, fit, generate
from portrait_illumination_1124 import lighting
from portrait_supported_match_1124 import fractions, supported_check, tally


class ExposureTests(unittest.TestCase):
    def test_support(self):
        a = np.ones((512,512),bool)
        b = a.copy()
        b[192:280,128:256] = False
        record = dict(guarded=True,scores=[1.]*4)
        self.assertTrue(supported_check(record,fractions(a,a)))
        self.assertIsNone(supported_check(record,fractions(a,b)))
        self.assertIsNone(supported_check(dict(scores=None),[1.]*4))
        with self.assertRaises(ValueError):
            supported_check(record,[np.nan]*4)
        np.testing.assert_array_equal(fractions(a,b),fractions(b,a))
        self.assertEqual(tally([[dict(supported=None)],[dict(supported=True,local=[True]*4)]],[0]),[1,1,1])

    def test_shutter_invariance(self):
        rng = np.random.default_rng(124)
        raw = rng.integers(40,200,(512,512,3),dtype=np.uint8)
        prior = np.roll(raw,1,axis=1)
        refs = np.stack([np.roll(raw,i-3,axis=1)for i in range(7)])
        masks = np.ones(refs.shape[:3],bool)
        a,b = moments(raw,prior,refs,masks)
        model = fit([(a,b),(a,b[:,::-1])])
        self.assertEqual(model.shape,(3,32))
        self.assertTrue(np.isfinite(model).all())
        self.assertGreater(np.linalg.norm(model[1]),0.)
        np.testing.assert_allclose(model[0],fit([(a,b),(a,b)])[0],atol=1.e-5)
        with self.assertRaises(ValueError):
            moments(raw,prior,refs,~masks)
        with self.assertRaises(ValueError):
            fit([(a,b)])

    def test_frozen_input(self):
        raw = np.full((512,512,3),110,np.uint8)
        z = generate(raw,raw,np.ones(raw.shape[:2]),np.ones((3,32),'f'))
        self.assertTrue((z==110).all())
        self.assertEqual(z.shape,(12,512,512,3))
        other = raw.copy()
        other[:,200:220] = 130
        z = generate(raw,other,np.zeros(raw.shape[:2]),np.ones((3,32),'f'))
        self.assertTrue((z==110).all())
        with self.assertRaises(ValueError):
            design(raw,other[:-1])
        with self.assertRaises(ValueError):
            generate(raw,other,np.zeros(raw.shape[:2]),np.full((3,32),np.nan))

    def test_lighting(self):
        raw = np.full((512,512,3),[10,20,80],dtype=np.uint8)
        pics = lighting(raw)
        self.assertEqual(pics.shape,(3,512,512,3))
        self.assertEqual(pics.dtype,np.uint8)
        self.assertGreater(pics[1].mean(),pics[0].mean())
        self.assertLess(np.ptp(pics[2,0,0]),np.ptp(pics[1,0,0]))
        self.assertFalse(lighting(np.zeros_like(raw)).any())
        with self.assertRaises(ValueError):
            lighting(raw[1:])