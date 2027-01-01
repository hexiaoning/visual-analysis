import unittest
import numpy as np
from portrait_screen_recall_1061 import rerank, slopes


class RecallTest(unittest.TestCase):
    def setUp(self):
        u = np.arange(512,dtype='f')
        self.pic = np.repeat((120 + 80*np.sin(u/14)).astype('uint8')[None,:,None],
                             512,axis=0).repeat(3,axis=2)
        row = dict(clear=True,detector=.7,eye=.85,train=.8)
        self.record = dict(rows=[row]*3,links=[(0,1)])

    def test_respects_polarity_and_links(self):
        views = [self.pic,255-self.pic,self.pic.copy()]
        keep,quality = rerank(self.pic,views,self.record,[.9]*3)
        self.assertEqual(keep,[0])
        self.assertGreater(quality[0],quality[1])

    def test_filter(self):
        keep,q = rerank(self.pic,[self.pic]*3,self.record,[np.nan,.1,.79])
        self.assertEqual(keep,[])
        self.assertEqual(q,[None]*3)

    def test_flat(self):
        self.assertTrue(all(np.isfinite(x).all() for x in slopes(np.zeros_like(self.pic))))

    def test_invalid(self):
        with self.assertRaises(ValueError):
            rerank(self.pic,[],self.record,[])

    def test_highlight(self):
        from portrait_screen_recall_1061 import highlight_probe
        x = np.full((512,512,3),110,np.uint8)
        x[50:70,120:140] = 255
        self.assertIsNone(highlight_probe(x))
        x[208:228,152:172] = 255
        repaired,mask = highlight_probe(x)
        self.assertTrue(mask[215,160])
        self.assertFalse(mask[65,130])
        np.testing.assert_array_equal(repaired[mask==0],x[mask==0])
        self.assertEqual(x[215,160,0],255)

    def test_warm_glare_and_low_contrast(self):
        from portrait_screen_recall_1061 import highlight_probe
        x = np.full((512,512,3),180,np.uint8)
        x[220:240,150:170] = [200,224,232]
        self.assertIsNotNone(highlight_probe(x))
        x[:] = 211
        x[220:240,150:170] = 232
        self.assertIsNone(highlight_probe(x))