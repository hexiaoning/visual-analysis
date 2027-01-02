from itertools import product
import unittest
import cv2
import numpy as np
from portrait_color_flow_1156 import solve, tree, evidence, SHIFTS


class ColorFlow(unittest.TestCase):
    def test_tree(self):
        for vertical in (False,True):
            edges = tree(vertical)
            self.assertEqual(len(edges),359)
            self.assertEqual(len({b for _,b in edges}),359)
            for a,b in edges:
                dx,dy = np.subtract(divmod(a,20),divmod(b,20))
                self.assertEqual(abs(dx)+abs(dy),1)

    def test_exact(self):
        errors = np.random.default_rng(3).normal(size=(5,3,2))
        offsets = np.array([[0,0],[2,0],[0,2]])
        edges = [(1,0),(1,2),(2,3),(2,4)]
        def energy(ids):
            v = errors[np.arange(5),ids]
            u = offsets[list(ids)]
            cost = np.log1p((v*v).sum(1)).sum()+.035*(u*u).sum()
            for p,q in edges:
                cost += 1.6*np.log1p(np.sum((u[p]-u[q])**2)/10)
                cost += .75*np.log1p(np.sum((v[p]-v[q])**2))
            return cost
        optimum = min(product(range(3),repeat=5),key=energy)
        actual = solve(errors,offsets,edges,[51,51])
        np.testing.assert_array_equal(actual[0],offsets[list(optimum)])
        np.testing.assert_array_equal(actual[1],actual[2])
        marginals = solve(errors,offsets,edges,moments=True)
        table = np.zeros((5,3))
        for ids in product(range(3),repeat=5):
            table[np.arange(5),ids] += np.exp(-energy(ids))
        table /= table.sum(1,keepdims=True)
        np.testing.assert_allclose(marginals,table,atol=1.e-8)

    def test_offsets(self):
        p = np.random.default_rng(10).integers(0,256,(512,512,3),dtype=np.uint8)
        obs = np.uint8(p.reshape(32,16,32,16,3).mean((1,3)).round())
        d = evidence(obs,p,True)
        self.assertEqual(d.shape,(360,81,3))
        self.assertEqual(SHIFTS[40].tolist(),[0,0])
        self.assertLess(abs(d[:,40]).max(),.5)
        np.testing.assert_allclose(d[...,0],evidence(obs,p,False)[...,0])
        actual = p[152:168,88:104].mean((0,1))-p[160:176,96:112].mean((0,1))
        self.assertAlmostEqual(float(d[0,0,0]-d[0,40,0]),float(actual@[.114,.587,.299])/5,places=4)

    def test_cycle(self):
        with self.assertRaises(ValueError):
            solve(np.ones((3,2,1)),np.zeros((2,2)),[(0,1),(1,0)])