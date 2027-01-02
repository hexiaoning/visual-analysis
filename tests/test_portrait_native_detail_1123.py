import unittest
import numpy as np

from portrait_source_texture_1123 import conservative, source_bank, ungrid
from portrait_native_detail_1123 import sensor_bands, flow, generate


class NativeDetail(unittest.TestCase):
    def setUp(self):
        self.a = np.full((512,512,3),111,np.uint8)
        self.experts = np.repeat(self.a[None],12,axis=0)
        self.donors = self.experts[:2].copy()
        self.valid = np.ones((512,512),'f')

    def test_reflected_vote(self):
        # Disagreeing reflected pair cannot overwhelm two consistent estimates.
        self.experts[0] = 240
        self.experts[1::2] = 117
        x,y = sensor_bands(self.a,self.experts)
        np.testing.assert_allclose(x,111.,atol=.02)
        np.testing.assert_allclose(y,117.,atol=.001)
        self.experts[0::2] = 240
        np.testing.assert_allclose(sensor_bands(self.a,self.experts)[0],143.,atol=.001)

    def test_flow_limit(self):
        x = np.random.default_rng(123).normal(128.,24.,(512,512)).astype('f')
        t = flow(x,np.roll(x,12,axis=1))
        self.assertTrue(np.isfinite(t).all())
        self.assertLessEqual(np.linalg.norm(t,axis=2).max(),8.001)

    def test_flat(self):
        z = generate(self.a,self.valid,self.experts,self.donors)
        self.assertEqual(z.shape,(12,512,512,3))
        self.assertTrue((z==111).all())

    def test_validation(self):
        with self.assertRaises(ValueError):
            sensor_bands(self.a,self.experts[:-1])
        with self.assertRaises(ValueError):
            generate(self.a,self.valid*np.nan,self.experts,self.donors)
        with self.assertRaises(ValueError):
            generate(self.a,self.valid,self.experts,self.donors[:1])
    def test_source_bank(self):
        z = source_bank(self.a,self.valid,self.experts)
        self.assertEqual(z.shape,(6,512,512,3))
        self.assertTrue((z==111).all())
        self.assertTrue(np.array_equal(ungrid(self.a),self.a))
        with self.assertRaises(ValueError):
            source_bank(self.a,self.valid,self.experts[:4])

    def test_evidence_mask(self):
        self.experts[2:4] = 170
        self.valid[:,:250] = 0
        z = source_bank(self.a,self.valid,self.experts)
        self.assertTrue((z[:,:,:240]==111).all())
        self.assertTrue((z[:,:,280:]>111).all())

    def test_weakest_eligible(self):
        row = dict(clear=True,inner=[.95]*4,match=.98,feature=.92,clarity=2.,
                   detector=.8,periodicity=.03,eye=.9,train=.95,raw_eye=.9,raw_other=.9)
        report = dict(rows=[dict(row) for _ in range(6)])
        self.assertEqual(conservative(report,self.valid),[0])
        report['rows'][0]['clear'] = False
        self.assertEqual(conservative(report,self.valid),[3])
        report['rows'][3]['periodicity'] = .09
        self.assertEqual(conservative(report,self.valid),[1])
        self.valid[192:280,128:256] = 0
        self.assertEqual(conservative(report,self.valid),[])