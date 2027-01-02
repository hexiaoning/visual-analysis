import unittest
from unittest.mock import patch

import numpy as np
from portrait_paired_path_1193 import line,pair,upgrade,paired_ids


class TestPairedPath(unittest.TestCase):
    def test_line(self):
        for v in [(0,0),(12.25,-20.3),(0,64)]:
            k=line(v)
            self.assertAlmostEqual(float(k.sum()),1.,places=6)
            np.testing.assert_allclose(k,k[::-1,::-1],atol=1.e-6)
        with self.assertRaises(ValueError):
            line([1,np.nan])

    def test_motion_difference(self):
        a=np.full((512,512,3),110,'u1')
        prior=a.copy()
        prior[240:250,170:210]=55
        z=pair(a,prior,np.stack([a+7,a-7]),[6,0]).astype(int)
        np.testing.assert_array_equal(z[0]-z[1],14)
        np.testing.assert_array_equal(z[2]-z[3],14)
        with self.assertRaises(ValueError):
            pair(a,prior,a[None],[6,0])

    def setUp(self):
        row=dict(clear=True,feature=.85,eye=.9,train=.9,raw_eye=.91,raw_other=.82,
                 match=.87,clarity=2.,detector=.98,inner=[.91]*4,periodicity=.01)
        self.rows=[dict(row,clarity=2. if i<4 else 3.) for i in range(12)]
        self.z=np.zeros((12,512,512,3),'u1')

    @patch('portrait_motion_phase_1176.screen_score',return_value=.01)
    @patch('portrait_motion_phase_1176.rank',return_value=[3,2])
    def test_pair_preservation(self,rank,screen):
        r=dict(rows=self.rows,links=[[2,3],[4,5],[8,9]])
        self.assertEqual(upgrade(self.z,r),[8,9])
        self.rows[8]['feature']-=.04
        self.assertEqual(upgrade(self.z,r),[3,2])
        self.rows[8]['feature']+=.04
        r['links'].pop()
        self.assertEqual(upgrade(self.z,r),[3,2])
        rank.return_value=[1,3]
        self.assertEqual(upgrade(self.z,r),[1,3])

    def test_reject_unsupported(self):
        r=dict(rows=self.rows,links=[[0,1],[5,6]])
        self.assertEqual(paired_ids(r),[0,1])
        self.rows[1]['clear']=False
        self.assertEqual(len(paired_ids(r)),1)
        for q in self.rows:q['clear']=False
        self.assertEqual(paired_ids(r),[])

    @patch('portrait_paired_path_1193.upgrade')
    def test_source(self,upgrade):
        from portrait_paired_path_1193 import route
        cal=(-np.ones(9)*100,np.ones(9))
        upgrade.return_value=[1,2]
        self.assertEqual(route(self.z[0],self.z,{},cal),dict(source=True,ids=[]))
        upgrade.return_value=[5,4]
        self.assertEqual(route(self.z[0],self.z,{},cal),dict(source=False,ids=[5,4]))