import unittest
import numpy as np
import portrait_channel_fit_1189 as m


class TestChannel(unittest.TestCase):
    def setUp(self):
        self.q = np.full((512,512,3),100,'u1')

    def test_alignment(self):
        self.assertEqual(m.offsets(self.q),[0])
        self.q[266:273,160:224] = 10
        self.assertEqual(m.offsets(self.q),[0])
        self.q[266:273,290:350] = 10
        shift = m.offsets(self.q)[1]
        self.assertLessEqual(abs(shift-29),2)
        self.assertLess(m.warp(self.q,shift)[240,192,0],20)
        self.assertLess(m.warp(m.warp(self.q,shift),shift,True)[269,192,0],20)
        with self.assertRaises(ValueError):
            m.warp(self.q,50)

    def test_route(self):
        self.assertFalse(m.dark_cast(self.q))
        self.q[:]=[30,40,95]
        self.assertTrue(m.dark_cast(self.q))
        out=m.propose(self.q,lambda x:x)
        self.assertEqual(out.shape,(4,512,512,3))
        self.assertEqual(out.dtype,np.uint8)
        self.assertTrue(np.isfinite(out).all())
        self.assertEqual(m.eyelid(self.q)['quality'],0.)
        self.assertEqual(m.iris(self.q),[0,0])
        with self.assertRaises(ValueError):
            m.levels(self.q[1:])

    def test_suppression(self):
        self.q[231:249]=20
        a=m.soften(self.q)
        self.assertGreater(a[240,192,0],20)
        self.assertEqual(a[400,192,0],100)

    def test_filter_only_eligible(self):
        row=dict(detector=.8,feature=.8,eye=.9,train=.9,raw_eye=.9,
                 raw_other=.9,match=.9,clarity=1.,periodicity=0.,
                 inner=[.8]*4,clear=True,quality=10.)
        rows=[row,dict(row,quality=5.,clarity=4.),dict(row,quality=100.,clear=False)]
        self.assertEqual(m.shortlist(dict(rows=rows,links=[(0,1)])),[0])
        self.assertTrue(rows[1]['clear'])
        self.assertEqual(m.shortlist(dict(rows=[],links=[])),[])