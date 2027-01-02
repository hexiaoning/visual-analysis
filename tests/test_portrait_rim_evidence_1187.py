import unittest
from unittest.mock import patch

import numpy as np
import portrait_rim_evidence_1187 as m


class RimEvidence(unittest.TestCase):
    def test_consensus(self):
        p = np.zeros((4,512,512), 'f')
        p[:2,245:257,160:300] = .9
        self.assertFalse(m.support(p)[1]['active'])
        p[2] = p[0]
        self.assertTrue(m.support(p)[1]['active'])
        p[0,0,0] = np.nan
        with self.assertRaises(ValueError):
            m.support(p)

    def test_controls(self):
        q = np.full((512,512,3),120,'u1')
        prior = q.copy()
        prior[268:272,160:340] = 20
        mask = np.zeros((512,512),'f')
        mask[210:271,160:340] = .8
        self.assertTrue(m.verify(prior,prior,mask)['supported'])
        for raw in (q,np.roll(prior,16,axis=0)):
            self.assertFalse(m.verify(raw,prior,mask)['supported'])
        with self.assertRaises(ValueError):
            m.verify(q,prior,mask[:20])

    def test_conflict(self):
        q = np.full((512,512,3),120,'u1')
        z = np.stack([q]*4)
        for n,state in enumerate(['unsupported','uncertain','uncertain','consistent','consistent']):
            out,label = m.combine(q,z,[dict(supported=i<n) for i in range(4)])
            self.assertEqual(label,state)
            np.testing.assert_array_equal(out,z)

    @patch('portrait_display_probes_1115.select')
    def test_shortlist(self,select):
        report = dict(rows=[dict(clear=True) for _ in range(8)],links=[[0,1],[1,5]])
        m.shortlist(report,[dict(active=i<2,supported=i==1) for i in range(4)])
        rows,links = select.call_args.args
        self.assertEqual([v['clear'] for v in rows],[False,True,True,True])
        self.assertEqual(links,[(0,1)])
        self.assertTrue(report['rows'][0]['clear'])
        with self.assertRaises(ValueError):
            m.shortlist(report,[])