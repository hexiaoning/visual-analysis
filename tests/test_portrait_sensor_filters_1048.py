import unittest
import numpy as np

from portrait_sensor_filters_1048 import (
    BINS, N, accumulate, decode_pair, fit, gray, hybrid, restore, targets,
)


class SensorFilterTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(1048)
        self.image = self.rng.integers(0,256,(64,64,3),dtype=np.uint8)
        self.affine = np.float32([[8,0,0],[0,8,0]])

    def test_targets_ignore_frame_order(self):
        y = gray(self.image)
        refs = np.stack([np.roll(y,k,axis=0) for k in (-2,-1,1,2)])
        np.testing.assert_allclose(targets(y,refs),targets(y,refs[::-1]),atol=1.e-4)

    def test_static_identity(self):
        sums = np.zeros((BINS,N+5,N+5),'d')
        accumulate(sums,self.image,[self.image]*4,np.ones((64,64),'uint8'))
        bank = fit(sums)
        np.testing.assert_array_equal(bank,0.)
        result = restore(self.image,self.affine,bank)
        self.assertEqual(result.shape,(5,512,512,3))
        np.testing.assert_array_equal(result[0],result[-1])

    def test_constant_regions_unchanged(self):
        x=np.full_like(self.image,111)
        bank=self.rng.normal(size=(BINS,N,5)).astype('f')
        self.assertTrue((restore(x,self.affine,bank)==111).all())

    def test_hybrid_identity(self):
        np.testing.assert_array_equal(hybrid(self.image,self.image,1.),self.image)
        with self.assertRaises(ValueError):
            hybrid(self.image,self.image,-1.)

    def test_invalid_data(self):
        with self.assertRaises(ValueError):
            fit(np.zeros((BINS,N+5,N+5)))
        with self.assertRaises(ValueError):
            decode_pair(self.image,self.image,lambda x:x)
        with self.assertRaises(ValueError):
            restore(self.image,self.affine,np.full((BINS,N,5),np.nan))

    def test_coarse_guidance_constant(self):
        from portrait_sensor_filters_1048 import coarse_guidance
        x = np.full((512,512,3),120,'uint8')
        y = coarse_guidance(x,np.stack([x]*5),np.stack([x]*2))
        self.assertEqual(y.shape,(8,512,512,3))
        self.assertTrue((y==120).all())

    def test_integer_sample_locations(self):
        from portrait_sensor_filters_1048 import features, OFFSETS
        x=gray(self.image)
        z=features(x,np.array([15]),np.array([23]))
        for j,(dy,dx) in enumerate(OFFSETS):
            self.assertEqual(z[0,j],x[15+dy,23+dx]-x[15,23])

    def test_compensation_preserves_flat_source(self):
        from portrait_sensor_filters_1048 import compensate
        flat = np.full_like(self.image,117)
        result = compensate(flat,self.image)
        self.assertEqual(result.shape,(3,64,64,3))
        self.assertTrue((result==117).all())