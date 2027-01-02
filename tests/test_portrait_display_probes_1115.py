import unittest
import numpy as np
import portrait_display_probes_1115 as probes


class DisplayTests(unittest.TestCase):
    def setUp(self):
        self.pic = np.zeros((512,512,3),np.uint8)
        self.row = dict(clear=True,detector=.7,feature=.8,eye=.9,train=.9,
                        raw_eye=.8,raw_other=.8,inner=[.8]*4,match=.9,
                        clarity=2.,periodicity=.02)

    def test_selection(self):
        rows = [self.row]*3
        self.assertEqual(probes.select(rows,[(0,0),(0,1),(0,2)]),[0,1])
        self.assertEqual(probes.select(rows,[(0,1),(0,2),(1,2)]),[0,1,2])

    def test_gate(self):
        for change in (dict(feature=np.nan),dict(inner=[.9,.3,.8,.9]),
                       dict(periodicity=.06),dict(raw_eye=.5),dict(clear=False)):
            self.assertFalse(probes.select([{**self.row,**change}],[]))

    def test_grid(self):
        self.assertEqual(probes.periodicity(self.pic),0.)
        self.pic[:,::4]=255
        self.assertGreater(probes.periodicity(self.pic),.05)

    def test_alignment(self):
        with self.assertRaises(ValueError):
            probes.prepare(self.pic,np.zeros((2,3)))
        for fn in (probes.compress,probes.glare_probe,probes.channels,probes.condition):
            with self.assertRaises(ValueError):
                fn(self.pic,7)

    def test_replay(self):
        pic = np.random.default_rng(47).integers(256,size=self.pic.shape,dtype=np.uint8)
        score,width,_ = probes.replay(pic,pic)
        self.assertGreater(score,.99)
        self.assertEqual(width,3.)