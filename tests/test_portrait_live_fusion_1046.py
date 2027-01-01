import unittest
from unittest.mock import patch

import numpy as np

import portrait_live_fusion_1046 as live


class SingleFrameFusion(unittest.TestCase):
    def setUp(self):
        self.x = np.full((512,512,3), 110, dtype=np.uint8)

    def test_constant_and_shape(self):
        a, b = live.pool(self.x, lambda x: self.x)
        self.assertEqual(a.shape, (5,512,512,3))
        np.testing.assert_array_equal(a, np.stack([self.x]*5))
        np.testing.assert_array_equal(b, self.x)
        with self.assertRaises(ValueError):
            live.pool(self.x[::2], lambda x: x)

    def test_no_reference_required(self):
        # Force a constant pass margin. A duplicate cannot add another output.
        cal = (np.full(9,-100.), np.ones(9))
        with patch('portrait_echo_1008.fit', return_value=dict(eye=.8,train=.8)):
            frames, rec = live.infer(self.x, lambda x: self.x, cal, lambda x: .5)
            self.assertEqual(frames.shape,(12,512,512,3))
            self.assertEqual(len(rec['ids']),1)
            self.assertNotIn(11,rec['ids'])
            _, failed = live.infer(self.x, lambda x: self.x, cal, lambda x: .1)
            self.assertEqual(failed['ids'],[])

    def test_mirror_independent_gate(self):
        a = np.stack([self.x]*5)
        base = dict(rows=[dict(clear=False,detector=0.,eye=.8,train=.8)]*5,links=[])
        with (patch.object(live,'pool',return_value=(a,self.x)),
              patch.object(live,'adaptive',return_value=(a,base)),
              patch.object(live,'generate',return_value=np.stack([self.x]*6)),
              patch.object(live,'screen',side_effect=[dict(ids=[]),dict(ids=[0])])):
            _, rec = live.infer(self.x,None,None,None)
            self.assertEqual(rec['ids'],[11])
            self.assertEqual(rec['options'],[11])

    def test_cross_view_preserves_anchor(self):
        import portrait_cross_view_1046 as other
        good = dict(eye=.8, train=.8, clear=True, detector=.5)
        x = np.stack([self.x, self.x+5])
        with (patch.object(other,'neutral_candidates',return_value=x),
              patch.object(other,'screen',return_value=dict(
                  links=[(0,1),(0,2)],rows=[good,good,dict(good,eye=.95)]))):
            pics, rec = other.expand(self.x,x,[1],None,None,None)
            np.testing.assert_array_equal(pics[0], x[1])
            self.assertEqual(rec['ids'],[0,2])
            with self.assertRaises(ValueError):
                other.expand(self.x,x,[0,0],None,None,None)

    def test_cross_view_rejects_bad_replay(self):
        from portrait_cross_view_1046 import eligible
        self.assertFalse(eligible(dict(eye=.54, train=.95, clear=True, detector=.9)))
        self.assertFalse(eligible(dict(eye=.9, train=.95, clear=False, detector=.9)))

    def test_blue_cast_is_not_covering(self):
        from portrait_covering_1046 import covering, preserve
        raw = self.x.copy()
        raw[...,0] = 160
        self.assertFalse(covering(raw).any())
        pics = np.stack([self.x])
        np.testing.assert_array_equal(preserve(raw,pics),pics)

    def test_protect_only_covering(self):
        from portrait_covering_1046 import preserve
        raw = self.x.copy()
        raw[280:411,145:372,0] = 210
        result = preserve(raw,np.stack([self.x+10]))
        np.testing.assert_array_equal(result[0,330,256],raw[330,256])
        np.testing.assert_array_equal(result[0,200,256],self.x[200,256]+10)

    def test_recheck_and_abstain(self):
        from portrait_capture_pipeline_1046 import protect_selected
        x = self.x.copy()
        x[270:430,:,0] = 200
        a = np.stack([self.x])
        with patch('portrait_capture_pipeline_1046.screen',return_value=dict(ids=[])):
            y, report = protect_selected(x,a,dict(ids=[0]),None,None)
            self.assertEqual(len(y),0)
            self.assertEqual(report['ids'],[])
            y, report = protect_selected(x,a,dict(ids=[]),None,None)
            self.assertIsNone(report)
            self.assertEqual(len(y),0)