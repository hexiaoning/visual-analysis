import unittest
import numpy as np

from portrait_motion_dictionary_1047 import render, select
from portrait_endpoint_decoder_1047 import endpoints


class MotionTest(unittest.TestCase):
    def setUp(self):
        self.x = np.full((512,512,3), 140, np.uint8)
        self.lib = np.zeros((2,4,32,32,2),'f')

    def test_null_motion(self):
        path, m = select(self.x,self.x,self.lib)
        self.assertEqual(m['sources'], [-1,-1])
        pics = render(self.x,self.x,path)
        np.testing.assert_array_equal(pics,np.stack([self.x]*4))
        out = endpoints(self.x,self.x,pics,lambda x: self.fail('unexpected decode'))
        np.testing.assert_array_equal(out,pics[:2])

    def test_invalid_motion(self):
        with self.assertRaises(ValueError):
            select(self.x,self.x,self.lib[:0])
        self.lib[0,0,0,0,0] = np.nan
        with self.assertRaises(ValueError):
            render(self.x,self.x,self.lib[0])

    def test_decoding_is_local(self):
        a = np.stack([self.x]*4)
        a[1,205:260,140:220,:] -= 70
        out = endpoints(self.x,self.x,a,lambda x:x)
        self.assertEqual(out.shape,(2,512,512,3))
        np.testing.assert_array_equal(out[:,0,0], np.full((2,3),140))
        self.assertFalse(np.array_equal(out[0],out[1]))

    def test_translated_step(self):
        x = self.x.copy()
        x[:,195:210] = 10
        lib = self.lib.copy()
        lib[1,:,:,:,0] = np.asarray([-10,-5,5,10])[:,None,None]
        raw = np.rint(np.mean([np.roll(x,j,axis=1) for j in (-10,-5,5,10)],0)).astype('uint8')
        path, info = select(raw,x,lib)
        self.assertEqual(info['sources'][0],1)
        self.assertGreater(info['gain'][0],.1)
        np.testing.assert_allclose(path.mean(0),0.,atol=1.e-5)

    def test_smoothing_control(self):
        from portrait_motion_dictionary_1047 import verified_path
        from portrait_endpoint_decoder_1047 import extend_verified
        from unittest.mock import patch
        path,info = verified_path(self.x,self.x,self.lib)
        self.assertFalse(path.any())
        self.assertEqual(info['supported'],[False,False])
        with patch('portrait_exposure_replay_1038.screen', return_value=dict(links=[])):
            _,record = extend_verified(self.x,np.stack([self.x]),self.lib,
                                       lambda _:self.fail('unexpected decode'),None,None)
            self.assertEqual(record['ids'],[0])

    def test_library_order_is_not_a_face_source(self):
        from portrait_motion_dictionary_1047 import verified_path
        lib = np.random.default_rng(47).normal(size=self.lib.shape).astype('f')
        path,info = verified_path(self.x,self.x,lib)
        self.assertFalse(path.any())
        self.assertEqual(info['sources'],[-1,-1])

    def test_no_change_to_covered_areas(self):
        from unittest.mock import patch
        a = np.stack([self.x]*4)
        a[0,220:250,140:380] += 50
        with patch('portrait_endpoint_decoder_1047.covering',
                   return_value=np.ones((512,512),'f')):
            out = endpoints(self.x+20,self.x,a,lambda x:x)
        np.testing.assert_array_equal(out,np.stack([self.x,self.x]))