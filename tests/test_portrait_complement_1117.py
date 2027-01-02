import unittest
import numpy as np
from portrait_complement_1117 import candidates,select,split_views,colorize,harmonize


class ComplementTests(unittest.TestCase):
    def setUp(self):
        self.row=dict(clear=True,detector=.7,feature=.8,eye=.9,train=.9,
                      raw_eye=.8,raw_other=.8,inner=[.8]*4,match=.9,
                      clarity=2.,periodicity=.02)

    def test_near_tie(self):
        links=[(0,1),(1,2)]
        rows=[self.row,self.row,dict(self.row,feature=.81)]
        self.assertEqual(select(dict(rows=rows,links=links)),[0,1])
        rows[2]['feature']=.95
        self.assertEqual(select(dict(rows=rows,links=links)),[1,2])

    def test_anchor_must_pass(self):
        for change in (dict(clear=False),dict(detector=.1),dict(match=np.nan),
                       dict(inner=[1,1,.2,1]),dict(periodicity=.12)):
            rows=[dict(self.row,**change),self.row]
            self.assertEqual(select(dict(rows=rows,links=[(0,1)])),[1])

    def test_no_duplicates(self):
        rows=[self.row]*4
        self.assertEqual(select(dict(rows=rows,links=[])),[0])
        self.assertEqual(select(dict(rows=rows,links=[(0,1),(1,2),(2,3),(1,3)])),[1,2,3])

    def test_constant(self):
        raw=np.full((512,512,3),116,'uint8')
        x=np.broadcast_to(raw,(12,*raw.shape))
        valid=np.ones(raw.shape[:2],'f')
        bank=candidates(raw,valid,x,x[:5])
        self.assertEqual(bank.shape,(16,*raw.shape))
        self.assertTrue((harmonize(raw,split_views(raw,bank))==116).all())
        with self.assertRaises(ValueError):
            colorize(raw,raw,-.1)
        with self.assertRaises(ValueError):
            candidates(raw,valid,x,x[:4])