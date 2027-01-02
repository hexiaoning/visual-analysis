import unittest
import numpy as np
from portrait_region_panel_1171 import compose,grid,panel,camera_for,patches
from portrait_patch_posterior_1142 import disagreement


class RegionPanel(unittest.TestCase):
    def test_independent(self):
        obs = np.full((64,64,3),128,'u1')
        cam = camera_for(obs)
        rng = np.random.default_rng(17)
        pool = [cam.project_smooth(obs,rng.integers(256,size=(512,512,3),dtype='u1'))
                for _ in range(3)]
        rows,d,w = grid(pool)
        chosen = panel(d,w)
        self.assertEqual(chosen[0],0)
        self.assertEqual(len(rows),27)
        pics = [compose(obs,pool,rows[j])for j in chosen]
        for k,x in enumerate(pics):
            self.assertTrue(cam.contains(obs,x))
            for j in range(k):
                v = disagreement(patches(x),patches(pics[j]))
                self.assertGreater(v,.30)
                self.assertAlmostEqual(v,d[chosen[k],chosen[j]],places=6)

    def test_anchor(self):
        d = np.array([[0,.2,.6],[.2,0,.5],[.6,.5,0]])
        self.assertEqual(panel(d,d,3),[0,2])
        self.assertEqual(panel(d,d,1),[0])

    def test_duplicates(self):
        m = np.zeros((6,6))
        self.assertEqual(panel(m,m),[0])

    def test_invalid(self):
        with self.assertRaises(ValueError):
            compose(None,[None],[-1,0,0])
        with self.assertRaises(ValueError):
            panel(np.ones((3,3)),np.zeros((3,3)),2)

    def test_balanced(self):
        from portrait_region_panel_1171 import balanced
        d = np.ones((4,4))-np.eye(4)
        rows = np.array([[0,0,0],[0,1,0],[1,1,1],[1,0,1]])
        self.assertEqual(balanced(rows,d,d,3),[0,2,1])
        d[0,2]=d[2,0]=.29
        self.assertEqual(balanced(rows,d,d,3),[0,1,3])